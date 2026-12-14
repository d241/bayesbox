"""Turn a validated panel (see :mod:`bayesbox.contract`) into model inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def change_scores(panel: pd.DataFrame, baseline: int = 4, horizon: int = 4) -> pd.DataFrame:
    """One row per unit: mean outcome after entry minus mean outcome in the baseline.

    Uses the first ``horizon`` periods after entry (fewer if not yet observed).
    Units without any period after entry are dropped.
    """
    et = panel["event_time"]
    base = panel[(et < 0) & (et >= -baseline)].groupby("unit")["outcome"].mean()
    post_rows = panel[(et >= 0) & (et < horizon)]
    post = post_rows.groupby("unit")["outcome"].agg(["mean", "count"])
    group = panel.groupby("unit")["group"].first()
    out = pd.DataFrame({"group": group, "base": base}).join(post, how="inner")
    out = out.rename(columns={"mean": "post", "count": "n_post"})
    out["change"] = out["post"] - out["base"]
    return out.reset_index()


def to_causalpy_staggered(panel: pd.DataFrame) -> pd.DataFrame:
    """Columns for ``causalpy.StaggeredDifferenceInDifferences``.

    Control units are never treated (treatment time = inf); their pseudo-entry is
    not needed because the imputation estimator uses all untreated observations.
    """
    df = panel[["unit", "group", "period", "outcome", "event_time"]].copy()
    entry = panel["entry_period"].astype(float)
    df["treat_time"] = np.where(panel["group"] == 1, entry, np.inf)
    df["treated"] = ((panel["group"] == 1) & (panel["event_time"] >= 0)).astype(int)
    return df.reset_index(drop=True)
