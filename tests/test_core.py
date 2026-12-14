import numpy as np
import pandas as pd
import pytest

from bayesbox import contract, models, scenarios
from bayesbox.adapters import change_scores, to_causalpy_staggered


def small(effect=0.0, **kw):
    sc = scenarios.Scenario(effect=effect, n_treated=40, n_control=20, **kw)
    return scenarios.simulate(sc, seed=3)


def test_simulate_shape_and_truth():
    panel, truth = small()
    assert len(panel) == 60 * 12
    assert truth["annual_effect"] == 0.0
    _, truth = small(effect=0.5)
    assert truth["annual_effect"] > 0


def test_same_seed_same_baseline_across_effects():
    a, _ = small(effect=0.0)
    b, _ = small(effect=0.5)
    pre = (a["period"] < a["entry_period"]).to_numpy()
    np.testing.assert_allclose(a.loc[pre, "outcome"], b.loc[pre, "outcome"])


def test_validate_ok_and_event_time():
    panel, _ = small()
    df, rep = contract.validate(panel)
    assert rep.dropped_incomplete_baseline == 0
    assert set(df["event_time"]) == set(range(-4, 8))
    assert not rep.warnings


def test_validate_flags_gaps_and_drops_incomplete_baseline():
    panel, _ = small()
    unit0 = panel[panel["unit"] == 0]
    gap_row = unit0.index[5]  # a follow-up period -> gap
    base_row = unit0.index[0]  # a baseline period -> incomplete baseline
    df, rep = contract.validate(panel.drop(index=[gap_row, base_row]))
    assert rep.units_with_gaps == 1
    assert rep.dropped_incomplete_baseline == 1
    assert 0 not in set(df["unit"])


def test_validate_rejects_negative_outcome():
    panel, _ = small()
    panel.loc[0, "outcome"] = -1
    with pytest.raises(Exception):
        contract.validate(panel)


def test_cut_at_keeps_only_known_periods():
    panel, _ = small()
    cut = contract.cut_at(panel, as_of=6)
    assert cut["period"].max() == 5
    assert cut["entry_period"].max() == 5


def test_quarter_to_int():
    assert contract.quarter_to_int("2025Q4") - contract.quarter_to_int("2025Q1") == 3
    assert contract.quarter_to_int("2026Q1") - contract.quarter_to_int("2025Q4") == 1


def test_change_scores_by_hand():
    rows = []
    for unit, group, base, post in [(1, 1, 10.0, 7.0), (2, 0, 10.0, 12.0)]:
        for k in range(-4, 4):
            rows.append(dict(unit=unit, group=group, entry_period=4, period=4 + k,
                             outcome=base if k < 0 else post))
    df, _ = contract.validate(pd.DataFrame(rows))
    cs = change_scores(df).set_index("unit")
    assert cs.loc[1, "change"] == -3.0 and cs.loc[2, "change"] == 2.0


def test_causalpy_adapter():
    panel, _ = small()
    df, _ = contract.validate(panel)
    cp = to_causalpy_staggered(df)
    assert np.isinf(cp.loc[cp["group"] == 0, "treat_time"]).all()
    assert (cp.loc[cp["treated"] == 1, "event_time"] >= 0).all()


def test_models_have_cards():
    for name in models.available():
        card = models.load(name).card
        for key in ("question", "estimand", "assumptions", "fails_when"):
            assert card.meta.get(key), f"{name} card misses {key}"


def test_best_did_recovers_effect():
    panel, truth = scenarios.simulate(scenarios.PRESETS["parallel-effect"], seed=1)
    df, _ = contract.validate(panel)
    res = models.load("best_did").fit(df, draws=500)
    lo, hi = np.quantile(res.effect_draws, [0.05, 0.95])
    assert lo <= truth["annual_effect"] <= hi


@pytest.mark.slow
def test_staggered_did_recovers_effect_and_flags_trend_gap():
    m = models.load("staggered_did")
    panel, truth = scenarios.simulate(scenarios.PRESETS["parallel-effect"], seed=1)
    res = m.fit(contract.validate(panel)[0], draws=500)
    lo, hi = np.quantile(res.effect_draws, [0.05, 0.95])
    assert lo <= truth["annual_effect"] <= hi
    panel, _ = scenarios.simulate(scenarios.PRESETS["trend-gap-null"], seed=1)
    res = m.fit(contract.validate(panel)[0], draws=500)
    assert any("Pre-trend" in w for w in res.warnings)


def test_trend_diff_recovers_effect_and_handles_trend_gap():
    m = models.load("trend_diff")
    panel, truth = scenarios.simulate(scenarios.PRESETS["parallel-effect"], seed=1)
    res = m.fit(contract.validate(panel)[0], draws=500)
    lo, hi = np.quantile(res.effect_draws, [0.05, 0.95])
    assert lo <= truth["annual_effect"] <= hi
    panel, _ = scenarios.simulate(scenarios.PRESETS["trend-gap-null"], seed=1)
    res = m.fit(contract.validate(panel)[0], draws=500)
    lo, hi = np.quantile(res.effect_draws, [0.05, 0.95])
    assert lo <= 0 <= hi
