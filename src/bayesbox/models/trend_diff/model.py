"""DiD with group-specific baseline trends: hierarchical model on the log scale."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm

from bayesbox.models import ModelResult

PERIODS_PER_YEAR = 4
TAU = 0.02  # prior sd of the trend difference between groups (belief in parallel trends)


def _sample(model, draws, seed):
    try:
        import nutpie

        compiled = nutpie.compile_pymc_model(model)
        return nutpie.sample(compiled, draws=draws, tune=1000, chains=4, seed=seed, progress_bar=False)
    except ImportError:
        with model:
            return pm.sample(draws=draws, tune=1000, chains=4, random_seed=seed, progressbar=False)


def _post(idata, name):
    post = idata.posterior
    post = post.to_dataset() if hasattr(post, "to_dataset") else post  # ArviZ 1.x DataTree
    return post[name].stack(s=("chain", "draw")).transpose("s", ...).to_numpy()


def fit(panel: pd.DataFrame, *, draws: int = 1000, seed: int = 1, tau: float = TAU) -> ModelResult:
    warnings = []
    zeros = int((panel["outcome"] <= 0).sum())
    if zeros:
        warnings.append(f"{zeros} rows with zero outcome dropped (log scale).")
    obs = panel[panel["outcome"] > 0]

    units = np.sort(obs["unit"].unique())
    idx = np.searchsorted(units, obs["unit"].to_numpy())
    treated = panel.groupby("unit")["group"].first().loc[units].to_numpy()
    k = obs["event_time"].to_numpy().astype(float)
    post_k = np.maximum(k + 1, 0)
    log_y = np.log(obs["outcome"].to_numpy())

    with pm.Model() as model:
        mu_a = pm.Normal("mu_a", log_y.mean(), 1.0)
        sigma_a = pm.HalfNormal("sigma_a", 1.0)
        mu_b = pm.Normal("mu_b", 0.0, 0.05)
        delta_b = pm.Normal("delta_b", 0.0, tau)
        sigma_b = pm.HalfNormal("sigma_b", 0.05)
        gamma = pm.Normal("gamma", 0.0, 0.05)
        delta = pm.Normal("delta", 0.0, 0.05)
        sigma_y = pm.HalfNormal("sigma_y", 1.0)
        z_a = pm.Normal("z_a", 0, 1, shape=len(units))
        z_b = pm.Normal("z_b", 0, 1, shape=len(units))
        a = pm.Deterministic("a", mu_a + sigma_a * z_a)
        b = pm.Deterministic("b", mu_b + delta_b * treated + sigma_b * z_b)
        eta = a[idx] + b[idx] * k + (gamma - delta * treated[idx]) * post_k
        pm.Normal("log_y", eta, sigma_y, observed=log_y)

    idata = _sample(model, draws, seed)

    # Annual effect: same units, fitted model with and without delta
    t = treated == 1
    a_s, b_s = _post(idata, "a")[:, t], _post(idata, "b")[:, t]
    g, d, sy = (_post(idata, n)[:, None, None] for n in ("gamma", "delta", "sigma_y"))
    kk = np.arange(PERIODS_PER_YEAR)[None, None, :]
    base = np.exp(a_s[..., None] + b_s[..., None] * kk + g * (kk + 1) + sy**2 / 2)
    effect = (base * (1 - np.exp(-d * (kk + 1)))).sum(-1).mean(-1)

    if obs.loc[obs["group"] == 1, "event_time"].max() < PERIODS_PER_YEAR - 1:
        warnings.append("Less than a year observed after entry: the annual effect is an extrapolation.")

    def q(name, scale=1.0):
        v = _post(idata, name) * scale
        lo, med, hi = np.quantile(v, [0.05, 0.5, 0.95])
        return med, lo, hi

    rows = [("baseline trend, control (% per period)", *q("mu_b", 100)),
            ("trend difference treated - control (pp)", *q("delta_b", 100)),
            ("common change after entry (pp)", *q("gamma", 100)),
            ("effect on growth rate (pp, positive = slower)", *q("delta", 100))]
    details = pd.DataFrame(rows, columns=["parameter", "median", "lower 5 %", "upper 95 %"])
    med, lo, hi = q("delta_b", 100)
    if lo > 0 or hi < 0:
        warnings.append(f"Trends differ between groups ({med:.1f} pp per period); "
                        "the model extrapolates each group's own trend.")
    div = int(np.asarray(idata.sample_stats["diverging"]).sum())
    return ModelResult("trend_diff", effect, details, {"divergences": div, "tau": tau}, warnings)
