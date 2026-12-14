---
title: Staggered DiD with imputation (CausalPy)
source: CausalPy StaggeredDifferenceInDifferences (PyMC)
question: >
  How large is the effect in each period after entry, when units enter at
  different times, and does it build up over the first year?
estimand: >
  Sum of the average effects on the treated in event times 0 to 3 (first year
  after entry), in outcome units. Positive = reduction.
assumptions:
  - Parallel trends - untreated outcomes follow unit level plus a common time effect (two-way fixed effects).
  - No anticipation - outcomes before entry are not affected by the intervention.
  - Effects may differ by cohort and event time; staggered entry is handled correctly.
fails_when:
  - Treated and control units follow different trends - the counterfactual is extrapolated wrongly.
  - Units enter after an outcome peak - the baseline level is too high and the drop is read as an effect.
failure_scenario: trend-gap-null
---

The workhorse for staggered roll-outs. The model is fitted on all untreated
observations (controls and treated units before entry) and imputes the
untreated outcome for treated observations. The effect is observed minus
imputed, aggregated by event time.

Unlike the change-score model it shows the time course of the effect and
reports a **pre-trend check**: for treated units before entry the residuals
should be flat. A clear slope in the baseline residuals (reported as
"pre-trend slope") is a warning that parallel trends do not hold.

It still assumes parallel trends; the check only tells you when that is doubtful.

Implementation notes: the outcome is divided by its mean before fitting, because
CausalPy's default coefficient prior (Normal(0, 50)) assumes standardised data.
The imputed untreated outcome is drawn from the posterior predictive
(including residual noise), not only its expectation as in CausalPy's own
summary; otherwise intervals are too narrow.
