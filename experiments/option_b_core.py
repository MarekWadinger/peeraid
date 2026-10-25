"""Shared patch of the option-B runs (``option_b_prestatement.md``). Not an experiment.

``patched(orig, q, m)`` wraps ``unit_alarm_episodes`` so that ``baseline="optA"`` is the split baselines (outage on the
rolling baseline, persistent on the frozen one) and ``baseline="optB"`` is the frozen baseline plus the clipping gate
(q) and the off-delay (m) on the outage type; any other value is passed through.
"""


def patched(orig, q: float | None, m: int):
    def _uae(*a, baseline="frozen", **k):
        if baseline == "optA":
            return orig(*a, outage_baseline="rolling", persistent_baseline="frozen", **k)
        if baseline == "optB":
            return orig(*a, baseline="frozen", clip_quantile=q, off_delay=m, **k)
        return orig(*a, baseline=baseline, **k)

    return _uae
