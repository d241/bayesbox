"""Simulation scenarios with a known truth.

The data-generating process (per unit i, event time k relative to entry)::

    log y_ik = a_i + b_i * k - delta * treated_i * post_k + spike_ik + eps_ik
    a_i ~ Normal(level, sigma_level)
    b_i ~ Normal(slope + trend_gap * treated_i, sigma_slope)
    post_k = max(k + 1, 0),  delta = effect * slope

* ``effect``: share of the baseline growth that the intervention removes
  (0.5 = growth halves after entry). The effect builds up over time.
* ``trend_gap``: treated units grow faster (> 0) or slower (< 0) than controls,
  before and after entry. Violates parallel trends.
* ``spike``: treated units have an outcome spike in the last baseline period
  (selection after a peak, regression to the mean).

The output follows :mod:`bayesbox.contract`. ``truth`` holds the true annual
effect per treated unit in outcome units (first 4 periods after entry,
positive = reduction).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scenario:
    name: str = "parallel, effect 50 %"
    effect: float = 0.5
    trend_gap: float = 0.0
    spike: float = 0.0
    n_treated: int = 400
    n_control: int = 100
    n_cohorts: int = 8
    baseline: int = 4
    follow_up: int = 8
    level: float = float(np.log(1000.0))
    sigma_level: float = 0.6
    slope: float = 0.03
    sigma_slope: float = 0.02
    noise: float = 0.5


PRESETS = {
    "parallel-null": Scenario("parallel trends, no effect", effect=0.0),
    "parallel-effect": Scenario("parallel trends, effect 50 %", effect=0.5),
    "trend-gap-null": Scenario("treated grow slower, no effect", effect=0.0, trend_gap=-0.02),
    "spike-null": Scenario("peak before entry, no effect", effect=0.0, spike=0.5),
}


def simulate(scenario: Scenario = Scenario(), seed: int = 1) -> tuple[pd.DataFrame, dict]:
    s = scenario
    rng = np.random.default_rng(seed)
    n = s.n_treated + s.n_control
    group = np.r_[np.ones(s.n_treated, int), np.zeros(s.n_control, int)]
    cohort = np.r_[np.arange(s.n_treated) % s.n_cohorts, np.arange(s.n_control) % s.n_cohorts]
    ks = np.arange(-s.baseline, s.follow_up)

    a = rng.normal(s.level, s.sigma_level, n)
    b = rng.normal(s.slope + s.trend_gap * group, s.sigma_slope, n)
    eps = rng.normal(0.0, s.noise, (n, len(ks)))
    delta = s.effect * s.slope
    post = np.maximum(ks + 1, 0)
    spike = np.where(ks == -1, s.spike, 0.0)[None, :] * group[:, None]
    log_y = a[:, None] + b[:, None] * ks + spike - delta * group[:, None] * post + eps

    entry = cohort + s.baseline  # first entry at period `baseline`, so periods start at 0
    panel = pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n), len(ks)),
            "group": np.repeat(group, len(ks)),
            "entry_period": np.repeat(entry, len(ks)),
            "period": (entry[:, None] + ks[None, :]).ravel(),
            "outcome": np.exp(log_y).ravel(),
        }
    )

    # True annual effect: expected reduction over k = 0..3 for treated units
    k4 = np.arange(4)
    t = group == 1
    no_effect = np.exp(a[t, None] + b[t, None] * k4 + s.noise**2 / 2)
    annual = float((no_effect * (1 - np.exp(-delta * (k4 + 1)))).sum(1).mean())
    truth = {"annual_effect": annual, "scenario": asdict(s)}
    return panel, truth
