"""Staggered DiD (imputation estimator) via CausalPy, summarised as an annual effect."""

from __future__ import annotations

import numpy as np
import pandas as pd

import causalpy as cp
from bayesbox.adapters import to_causalpy_staggered
from bayesbox.models import ModelResult

PERIODS_PER_YEAR = 4


def _sampler() -> dict:
    try:
        import nutpie  # noqa: F401

        return {"nuts_sampler": "nutpie"}
    except ImportError:
        return {}


def fit(panel: pd.DataFrame, *, draws: int = 1000, seed: int = 1) -> ModelResult:
    df = to_causalpy_staggered(panel)
    # CausalPy's default coefficient prior is Normal(0, 50), made for standardised data.
    # Scale the outcome to mean 1 so unit and period effects are not shrunk to zero.
    scale = float(df["outcome"].mean())
    df["outcome"] = df["outcome"] / scale
    model = cp.pymc_models.LinearRegression(
        sample_kwargs={"draws": draws, "tune": 1000, "chains": 4, "random_seed": seed,
                       "progressbar": False, **_sampler()}
    )
    result = cp.StaggeredDifferenceInDifferences(
        df,
        formula="outcome ~ 1 + C(unit) + C(period)",
        unit_variable_name="unit",
        time_variable_name="period",
        treated_variable_name="treated",
        treatment_time_variable_name="treat_time",
        model=model,
    )

    # Posterior draws of the effect for every observation: observed - imputed (untreated)
    data = result.data_
    mu = result.y_pred.isel(treated_units=0).stack(s=("chain", "draw")).transpose("s", ...).to_numpy()
    # CausalPy uses the expected counterfactual (mu). The missing untreated outcome also
    # has noise, so we draw it from the posterior predictive (mu + sigma * z); otherwise
    # intervals are too narrow.
    sigma = result.idata.posterior["y_hat_sigma"].stack(s=("chain", "draw")).to_numpy()
    rng = np.random.default_rng(seed)
    y0 = mu + sigma.reshape(-1, 1) * rng.standard_normal(mu.shape)
    tau = scale * (data["outcome"].to_numpy()[None, :] - y0)  # (samples, obs), outcome units
    treated_unit = (data["group"] == 1).to_numpy()
    et = data["event_time"].to_numpy()

    rows, warnings = [], []
    by_k = {}
    for k in sorted(set(et[treated_unit])):
        sel = treated_unit & (et == k)
        d = -tau[:, sel].mean(1)  # positive = reduction
        by_k[k] = d
        rows.append({"event time": int(k), "effect": d.mean(), "lower 5 %": np.quantile(d, 0.05),
                     "upper 95 %": np.quantile(d, 0.95), "observations": int(sel.sum())})
    details = pd.DataFrame(rows)

    year = list(range(PERIODS_PER_YEAR))
    if all(k in by_k for k in year):
        effect = np.sum([by_k[k] for k in year], axis=0)
    else:
        effect = None
        warnings.append("The first year after entry is not observed yet; no annual effect.")

    # Pre-trend check: slope of the baseline residuals of treated units over event time
    pre = [k for k in by_k if k < 0]
    diagnostics = {}
    if len(pre) >= 3:
        x = np.array(pre, float) - np.mean(pre)
        resid = np.stack([-by_k[k] for k in pre], axis=1)  # outcome units, not sign-flipped
        slope = (resid * x).sum(1) / (x**2).sum()
        lo, hi = np.quantile(slope, [0.05, 0.95])
        diagnostics["pre-trend slope (per period)"] = f"{np.median(slope):.1f} [{lo:.1f}, {hi:.1f}]"
        if lo > 0 or hi < 0:
            warnings.append(
                "Pre-trend check: treated units drift relative to the model already before entry "
                f"({np.median(slope):.1f} per period). Parallel trends are doubtful."
            )
    return ModelResult("staggered_did", effect, details, diagnostics, warnings)
