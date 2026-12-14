"""Data contract for panel data with an intervention.

One row per unit and period. Periods are consecutive integers (for quarters use
:func:`quarter_to_int`). Every unit has an entry period; for control units this
is the pseudo-entry from matching.

Required columns
----------------
unit          identifier (pseudonymised)
group         1 = treated group, 0 = control group (constant per unit)
entry_period  period of (pseudo-)entry (constant per unit)
period        period of the observation
outcome       outcome in the period, e.g. costs (>= 0)

Rules that the schema alone cannot express are checked in :func:`validate`:

* a period with zero outcome is a row with ``outcome = 0``; a missing row means
  "unknown", not zero
* every unit needs a complete baseline (``baseline`` periods before entry)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import pandera.pandas as pa

REQUIRED = ["unit", "group", "entry_period", "period", "outcome"]

SCHEMA = pa.DataFrameSchema(
    {
        "unit": pa.Column(nullable=False),
        "group": pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
        "entry_period": pa.Column(int, coerce=True),
        "period": pa.Column(int, coerce=True),
        "outcome": pa.Column(float, pa.Check.ge(0), coerce=True),
    },
    unique=["unit", "period"],
    strict=False,
)


def quarter_to_int(q: str) -> int:
    """'2025Q3' -> consecutive integer (year * 4 + quarter - 1)."""
    year, quarter = q.upper().split("Q")
    return int(year) * 4 + int(quarter) - 1


@dataclass
class ContractReport:
    n_units: dict[int, int]
    n_rows: int
    zero_share: dict[int, float]
    dropped_incomplete_baseline: int
    units_with_gaps: int
    warnings: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [
            f"Units: treated {self.n_units.get(1, 0)}, control {self.n_units.get(0, 0)}; rows {self.n_rows}",
            "Share of zero outcomes: "
            + ", ".join(f"{'treated' if g else 'control'} {v:.1%}" for g, v in sorted(self.zero_share.items())),
        ]
        if self.dropped_incomplete_baseline:
            out.append(f"Dropped {self.dropped_incomplete_baseline} units without complete baseline")
        return out + [f"WARNING: {w}" for w in self.warnings]


def validate(panel: pd.DataFrame, baseline: int = 4) -> tuple[pd.DataFrame, ContractReport]:
    """Check the panel against the contract. Returns the cleaned panel and a report.

    Raises ``pandera.errors.SchemaError`` if the schema is violated.
    """
    df = SCHEMA.validate(panel[REQUIRED + [c for c in panel.columns if c not in REQUIRED]].copy())
    warnings: list[str] = []

    for col in ("group", "entry_period"):
        if (df.groupby("unit")[col].nunique() > 1).any():
            raise ValueError(f"'{col}' must be constant per unit")

    df["event_time"] = df["period"] - df["entry_period"]

    # Gaps: missing rows between a unit's first and last period
    span = df.groupby("unit")["period"].agg(["min", "max", "count"])
    gaps = int(((span["max"] - span["min"] + 1) != span["count"]).sum())
    if gaps:
        warnings.append(
            f"{gaps} units have missing periods between their first and last row. "
            "A missing row means 'unknown', not zero - check that zero outcomes are exported as 0."
        )

    # Complete baseline
    base = df[(df["event_time"] < 0) & (df["event_time"] >= -baseline)]
    complete = base.groupby("unit")["period"].nunique() == baseline
    keep = complete[complete].index
    dropped = int(df["unit"].nunique() - len(keep))
    df = df[df["unit"].isin(keep) & (df["event_time"] >= -baseline)].copy()

    zero_share = df.groupby("group")["outcome"].apply(lambda s: float((s == 0).mean())).to_dict()
    if any(v > 0.01 for v in zero_share.values()):
        warnings.append("More than 1 % zero outcomes: log-scale models need a hurdle part.")

    units = df.drop_duplicates("unit")["group"].value_counts().to_dict()
    if units.get(1, 0) == 0 or units.get(0, 0) == 0:
        warnings.append("Both a treated and a control group are needed for DiD models.")

    report = ContractReport(
        n_units={int(k): int(v) for k, v in units.items()},
        n_rows=len(df),
        zero_share={int(k): v for k, v in zero_share.items()},
        dropped_incomplete_baseline=dropped,
        units_with_gaps=gaps,
        warnings=warnings,
    )
    return df.reset_index(drop=True), report


def cut_at(panel: pd.DataFrame, as_of: int) -> pd.DataFrame:
    """What is known at period ``as_of`` (exclusive): entered units, completed periods."""
    return panel[(panel["entry_period"] < as_of) & (panel["period"] < as_of)].copy()
