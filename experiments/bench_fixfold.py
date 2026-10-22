# type: ignore
"""Fold-level derived quantities for the opponent fixes (S2 floor, S3 / S8 episode tables, S4 sensitivity rows).

Nothing is tuned and no new data are used: the folds are the ones of ``bench_core.Bench`` and the methods are the
benchmark's own functions at their published / nominal calibration (eps = 0.5). The run stores, per fleet:

- the scored episodes (unit, onset, end), so the stored per-episode detection delays of the ``bench_<fleet>`` runs can
  be re-aggregated (paired tests, duration strata) without reloading data;
- the **label-free unlabelled-event floor** (OURS, not a field measure): the false, non-exempt openings of a fixed
  set of independent-looking detectors (``consensus_methods`` at nominal eps) are marked on a +-``window`` day band;
  a cluster of days covered by at least K different methods is an event several detectors agree on that no label
  covers. ``floor`` = clusters per unit-year. K = 2, 3 and 4 are all reported; K = 3 is the pre-declared headline.
- sensitivity rows for the Tier A competitors whose most rate-moving deviation can be varied with existing
  arguments (S4), scored with the benchmark's own scorer.
"""

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection import competitors as _cp
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _core():
    path = Path(__file__).with_name("bench_core.py")
    spec = importlib.util.spec_from_file_location("experiments.bench_core", path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Config(ExperimentConfig):
    fleets: list[str]
    eps: float = 0.5
    consensus_k: list[int] = [2, 3, 4]
    consensus_window: int = 3
    consensus_perm: int = 20
    """Chance null added AFTER the first run (raw K = 3 floors on 7333 looked inflated by coincidences): every method's
    coverage of every unit is rolled by an independent random shift and the clusters are recounted."""
    consensus_methods: list[str] = [
        "rule_xy", "peers_leloux", "daily_z", "cambron_ewma", "papatheou_evs", "cosmo_pub", "leloux_pub",
        "ticket_controller",
    ]  # fmt: skip


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Sens(_S):
    name: str
    parent: str
    deviation: str
    n_open: int
    n_false: int
    n_false_exempt: int
    recall: float
    far_day: float
    n_normal: float
    unit_years: float


class FleetOut(_S):
    fleet: str
    unit_years: float
    episodes: list[tuple[str, str, str]]
    """(unit, onset, end) of every scored episode, in the order of the stored ``ttd`` lists."""
    consensus_n_methods: int
    floor: dict[str, float]
    """K -> clusters per unit-year."""
    floor_null: dict[str, float]
    """K -> clusters per unit-year under independent random shifts (mean over permutations)."""
    floor_null_sd: dict[str, float]
    floor_clusters: dict[str, int]
    false_openings_in_cluster: dict[str, float]
    """method -> share of its false non-exempt openings inside a K = 3 cluster."""
    method_false_exempt: dict[str, int]
    sens: list[Sens]


class Result(ExperimentResult):
    eps: float
    consensus_window: int
    fleets: list[FleetOut]


def masks(c: Any, b: Any, tickets: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(openings in the monitored window, false mask, in-exempt mask): the logic of ``jam_core.score_tickets``."""
    J = c._jam
    fold, ctx = b.fold, b.ctx
    tk = tickets[tickets["unit"].isin(ctx.units)]
    tk = tk[(tk["open"] >= fold.hist_end) & (tk["open"] <= fold.X.index[-1])].reset_index(drop=True)
    g = pd.Timedelta(days=J.GRACE)
    false = np.ones(len(tk), dtype=bool)
    in_ex = np.zeros(len(tk), dtype=bool)
    ex = fold.exempt
    for u, grp in tk.groupby("unit"):
        idx = grp.index.to_numpy()
        mine = ctx.ey[ctx.ey["unit"] == u]
        if len(mine):
            false[idx] = ~J._within(grp["open"].to_numpy(), mine["onset"].to_numpy(), (mine["end"] + g).to_numpy())
        if ex is not None and u in ex.columns:
            cs = ex[u].to_numpy().cumsum()
            po = ex.index.get_indexer(grp["open"], method="bfill")
            pc = ex.index.get_indexer(grp["close"], method="ffill")
            before = np.where(po > 0, cs[np.maximum(po - 1, 0)], 0)
            ok = (po >= 0) & (pc >= 0)
            in_ex[idx] = ok & (cs[np.maximum(pc, 0)] - before > 0)
    return tk, false, in_ex


def _clusters(cover: dict[str, np.ndarray], k: int) -> int:
    count = sum(v.astype(int) for v in cover.values())
    hit = count >= k
    starts = hit & ~np.vstack([np.zeros((1, hit.shape[1]), dtype=bool), hit[:-1]])
    return int(starts.sum())


def consensus(c: Any, b: Any, outs: dict[str, Any], ks: list[int], window: int, n_perm: int, seed: int
              ) -> tuple[dict, dict, dict, dict, dict, dict]:  # fmt: skip
    """Clusters of days covered by >= K methods' false non-exempt openings (+- window days), per unit."""
    days = b.fold.X.index
    units = list(b.ctx.units)
    cover = {m: np.zeros((len(days), len(units)), dtype=bool) for m in outs}
    pts: dict[str, list[tuple[int, int]]] = {m: [] for m in outs}
    nfe: dict[str, int] = {}
    for m, out in outs.items():
        tk, false, in_ex = masks(c, b, out[1])
        sel = tk[false & ~in_ex]
        nfe[m] = len(sel)
        for u, d in zip(sel["unit"], sel["open"], strict=True):
            j = units.index(u)
            i = days.get_indexer([d], method="nearest")[0]
            cover[m][max(0, i - window) : i + window + 1, j] = True
            pts[m].append((i, j))
    uy = b.ctx.unit_years
    floor, clusters, inshare, null_mean, null_sd = {}, {}, {}, {}, {}
    count = sum(v.astype(int) for v in cover.values())
    rng = np.random.default_rng(seed)
    perms = []
    for _ in range(n_perm):
        sh = {m: np.column_stack([np.roll(v[:, j], int(rng.integers(1, len(days)))) for j in range(v.shape[1])])
              for m, v in cover.items()}  # fmt: skip
        perms.append(sh)
    for k in ks:
        hit = count >= k
        n = _clusters(cover, k)
        clusters[str(k)] = n
        floor[str(k)] = n / uy
        nulls = np.array([_clusters(sh, k) for sh in perms]) / uy if perms else np.array([float("nan")])
        null_mean[str(k)] = float(nulls.mean())
        null_sd[str(k)] = float(nulls.std())
        if k == 3:
            for m, p in pts.items():
                inshare[m] = float(np.mean([hit[i, j] for i, j in p])) if p else float("nan")
    return floor, clusters, inshare, nfe, null_mean, null_sd


def sensitivity(c: Any, b: Any, eps: float) -> list[Sens]:
    """One row per Tier A competitor whose most rate-moving deviation can be changed with existing arguments."""
    rows: list[tuple[str, str, str, Any]] = []
    hist, mon = b.ctx.hist, b.ctx.mon

    # Cambron: the paper fixes sigma_i on ONE reference year assumed fault-free; the benchmark uses the whole history.
    cam = c._alarm_out(c._units(b, _cp.cambron_ewma(hist.iloc[-365:], mon, k=3.0, groups="fleet")))
    rows.append(
        ("cambron_ewma_ref365", "cambron_ewma", "sigma_i from the last 365 history rows (one reference year)", cam)
    )
    # Papatheou: the EVS limit rests on block maxima; the block length sets the tail extrapolation.
    pap = c._alarm_out(c._units(b, _cp.papatheou_evs(hist, mon, alpha=0.01, block=30, groups="fleet")))
    rows.append(("papatheou_evs_block30", "papatheou_evs", "GEV block length 30 d instead of 7 d", pap))
    # Ali: the code's 99th-percentile threshold is IN-SAMPLE over the whole series; the benchmark uses the history only.
    sc, ok = c.ali_frames(b)
    n_h = b.n_hist
    s = sc.to_numpy(dtype=float)
    okv = ok.to_numpy() & ~np.isnan(s) & (s < _cp.ALI_SILENT_SCORE)
    thr = float(np.quantile(s[okv], 0.99)) if okv.any() else np.inf
    al = pd.DataFrame(np.nan_to_num(s[n_h:], nan=-np.inf) > thr, index=sc.index[n_h:], columns=sc.columns)
    rows.append(
        (
            "ali_insample_threshold",
            "ali_peer_index",
            "99th-percentile threshold over the whole series (in-sample, as the code)",
            c._alarm_out(c._units(b, al)),
        )
    )
    out = []
    for name, parent, dev, o in rows:
        met, _, _ = c.score(b, o, eps, None)
        out.append(Sens(name=name, parent=parent, deviation=dev, n_open=int(met["n_open"]), n_false=int(met["n_false"]),
                        n_false_exempt=int(met["n_false_exempt"]), recall=float(met["recall"]),
                        far_day=float(met["far_day"]), n_normal=float(met["n_normal"]),
                        unit_years=float(met["unit_years"])))  # fmt: skip
    return out


def run(config: Config) -> Result:
    c = _core()
    ms = {m.name: m for m in c.methods()}
    fleets = []
    for fl in config.fleets:
        b = c.Bench(fl)
        outs = {m: ms[m].nominal(b, config.eps) for m in config.consensus_methods}
        floor, clusters, inshare, nfe, nmean, nsd = consensus(c, b, outs, config.consensus_k, config.consensus_window,
                                                              config.consensus_perm, config.seeds[0])  # fmt: skip
        sc = b.ctx.scored
        eps_list = [(str(u), str(pd.Timestamp(o).date()), str(pd.Timestamp(e).date()))
                    for u, o, e in zip(sc["unit"], sc["onset"], sc["end"], strict=True)]  # fmt: skip
        fleets.append(FleetOut(fleet=fl, unit_years=float(b.ctx.unit_years), episodes=eps_list,
                               consensus_n_methods=len(outs), floor=floor, floor_null=nmean,
                               floor_null_sd=nsd, floor_clusters=clusters,
                               false_openings_in_cluster=inshare, method_false_exempt=nfe,
                               sens=sensitivity(c, b, config.eps)))  # fmt: skip
    return Result(eps=config.eps, consensus_window=config.consensus_window, fleets=fleets)
