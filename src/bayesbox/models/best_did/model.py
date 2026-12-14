"""BEST (Kruschke 2013) on per-unit change scores = a Bayesian naive DiD."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm

from bayesbox.adapters import change_scores
from bayesbox.models import ModelResult

PERIODS_PER_YEAR = 4


def fit(panel: pd.DataFrame, *, draws: int = 1000, seed: int = 1) -> ModelResult:
    cs = change_scores(panel, baseline=4, horizon=PERIODS_PER_YEAR)
    y = cs["change"].to_numpy()
    g = cs["group"].to_numpy()  # 0 = control, 1 = treated
    m, s = y.mean(), y.std()

    with pm.Model():
        mu = pm.Normal("mu", m, 10 * s, shape=2)
        sigma = pm.Uniform("sigma", s / 1000, s * 1000, shape=2)
        nu = pm.Exponential("nu_minus_one", 1 / 29) + 1
        pm.StudentT("change", nu=nu, mu=mu[g], sigma=sigma[g], observed=y)
        idata = pm.sample(draws=draws, tune=1000, chains=4, random_seed=seed, progressbar=False)

    mu_draws = idata.posterior["mu"].stack(s=("chain", "draw")).to_numpy()  # (2, samples)
    effect = PERIODS_PER_YEAR * (mu_draws[0] - mu_draws[1])

    warnings = []
    partial = int((cs["n_post"] < PERIODS_PER_YEAR).sum())
    if partial:
        warnings.append(f"{partial} units have fewer than {PERIODS_PER_YEAR} periods after entry; their follow-up mean is partial.")
    details = pd.DataFrame(
        {
            "group": ["control", "treated"],
            "units": [int((g == 0).sum()), int((g == 1).sum())],
            "mean change per period": [y[g == 0].mean(), y[g == 1].mean()],
        }
    )
    div = int(idata.sample_stats["diverging"].sum())
    return ModelResult("best_did", effect, details, {"divergences": div}, warnings)
