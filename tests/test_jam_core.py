"""Adaptive-model + fixed-rule engines of the ``jam`` experiments (``experiments/jam_engine.py``)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from anomalydetection import fleetmon


def _engine():
    path = Path(__file__).resolve().parents[1] / "experiments" / "jam_engine.py"
    spec = importlib.util.spec_from_file_location("jam_engine_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["jam_engine_under_test"] = module
    spec.loader.exec_module(module)
    return module


en = _engine()


def _data(seed: int = 1, T: int = 400, N: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = rng.standard_normal((T, N)) * 0.02
    r[150:260, 0] -= 0.2
    r[300:305, 1] -= 0.3
    r[200:230, 2] = 0.01
    r[rng.random((T, N)) < 0.05] = np.nan
    return r


def test_fast_engine_matches_the_fleetmon_innovations() -> None:
    r = _data()
    e = en.innovations(r, en.Amr("fast", 30), 0.0)
    ref = fleetmon._innovations(r, 30)
    assert (np.isfinite(e) == np.isfinite(ref)).all()
    np.testing.assert_allclose(e[np.isfinite(e)], ref[np.isfinite(ref)], atol=1e-12)


def test_sb_engine_matches_the_safeband_package_when_installed() -> None:
    pytest.importorskip("safeband")
    pytest.importorskip("river")
    from river.proba import Gaussian
    from river.utils import Rolling
    from safeband.anomaly import GaussianScorer

    r = _data()
    floor = 0.004
    e = en.innovations(r, en.Amr("sb", 30), floor)
    ref = np.full(r.shape, np.nan)
    for j in range(r.shape[1]):
        s = GaussianScorer(Rolling(Gaussian(), window_size=30), threshold=en.SB_Q, grace_period=20, t_a=8,
                           protect_anomaly_detector=True)  # fmt: skip
        g = s.gaussian
        for t in range(r.shape[0]):
            x = r[t, j]
            if not np.isfinite(x):
                continue
            f = False
            if g.n_samples >= 20:
                sd_raw = g.sigma
                bad = isinstance(sd_raw, complex) or not sd_raw > 0
                sd = 0.0 if bad else float(sd_raw)
                ref[t, j] = (x - float(g.mu)) / max(sd, floor)
                f = (g.n_samples > 20 and x != float(g.mu)) if bad else bool(s.predict_one(x))
            s._gated_learn(x, f)
    assert (np.isfinite(e) == np.isfinite(ref)).all()
    np.testing.assert_allclose(e[np.isfinite(e)], ref[np.isfinite(ref)], atol=1e-8)


def test_alpha_inverts_the_opening_rate_and_matches_a_simulation() -> None:
    for n, m in ((1, 1), (1, 3), (2, 3), (3, 7), (5, 3)):
        a, ok = en.alpha_of(1.0, n, m)
        assert ok
        assert en.opening_rate(a, n, m) == pytest.approx(1.0 / 365.25, rel=1e-9)
    a, _ = en.alpha_of(1.0, 3, 3)
    z = np.random.default_rng(0).standard_normal((400_000, 1))
    alarm = en.run_rule(z, en.k_of_alpha(a), 3, 3)
    opens = (alarm[1:] & ~alarm[:-1]).sum() + alarm[0].sum()
    assert opens / len(z) * 365.25 == pytest.approx(1.0, rel=0.1)
    # n = 1: lambda = alpha (1 - alpha)^m
    assert en.opening_rate(0.2, 1, 4) == pytest.approx(0.2 * 0.8**4)
    a_cap, resolvable = en.alpha_of(1e6, 1, 1)
    assert not resolvable and a_cap == pytest.approx(0.5, rel=1e-2)


def test_freeze_driver_equals_the_rule_when_no_alarm_ever_opens() -> None:
    r = _data(2)
    spec = en.Amr("sb", 30, freeze=True, n=3, m=3)
    k = 50.0  # nothing exceeds: freeze never acts
    a = en.run_amr_freeze(r, spec, 0.004, k)
    b = en.run_rule(en.innovations(r, spec, 0.004), k, 3, 3)
    assert not a.any() and (a == b).all()


def test_freeze_keeps_a_persistent_fault_alarmed_where_the_free_model_absorbs_it() -> None:
    rng = np.random.default_rng(3)
    r = rng.standard_normal((500, 3)) * 0.02
    r[200:, 0] -= 0.3  # persistent step on unit 0
    k = en.k_of_alpha(0.05)
    free = en.run_amr_freeze(r, en.Amr("sb", 30, freeze=False, n=3, m=3), 0.004, k)  # type: ignore[arg-type]
    held = en.run_amr_freeze(r, en.Amr("fast", 30, freeze=True, n=3, m=3), 0.004, k)
    fr = en.run_rule(en.innovations(r, en.Amr("sb", 30), 0.004), k, 3, 3)
    assert held[300:, 0].mean() > 0.9  # frozen model never learns the fault
    assert fr[400:, 0].mean() < 0.5 and free.shape == r.shape  # the unprotected-by-freeze model re-bases
