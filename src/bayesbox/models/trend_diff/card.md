---
title: DiD with group-specific trends (hierarchical, log scale)
source: own (PyMC)
question: >
  Did the treated group's outcome grow more slowly after entry than its own
  baseline trend would predict, relative to what happened in the control group
  after its (pseudo-)entry?
estimand: >
  Expected reduction of the outcome over the first 4 periods after entry per
  treated unit, comparing the fitted model with and without the effect (same
  units, same trends). Positive = reduction.
assumptions:
  - Each unit follows its own linear trend on the log scale (percentage growth); trends may differ between groups.
  - The trend difference between groups continues after entry (it is extrapolated, not assumed away).
  - The intervention changes the growth rate after entry; the effect builds up over time.
  - Changes after entry that are common to both groups (gamma) are learned from the control group.
fails_when:
  - Units enter right after an outcome peak - the peak bends the baseline trend (regression to the mean).
  - Trends are not linear on the log scale, e.g. growth that accelerates or saturates.
  - The intervention shifts the level instead of the growth rate (add a level term).
  - Outcomes are zero in more than a few periods (zero rows are dropped; add a hurdle part).
failure_scenario: spike-null
---

The model from the DAG: it replaces the yes/no pre-test for parallel trends with
a parameter. `delta_b` is the difference in baseline trends between groups, and
its uncertainty flows into the effect. With parallel trends it behaves like a
classic DiD; with a trend gap it extrapolates each group's own trend.

`TAU` in `model.py` is the prior width of the trend difference, i.e. how much
you believe in parallel trends. `TAU -> 0` gives the classic DiD, a large `TAU`
lets the data decide. Varying it is the sensitivity analysis.

Model (unit i, event time k, post_k = max(k + 1, 0))::

    log y_ik ~ Normal(a_i + b_i * k + (gamma - delta * treated_i) * post_k, sigma_y)
    a_i      ~ Normal(mu_a, sigma_a)
    b_i      ~ Normal(mu_b + delta_b * treated_i, sigma_b)
    delta_b  ~ Normal(0, TAU)
    mu_a ~ Normal(log mean outcome, 1); mu_b, gamma, delta ~ Normal(0, 0.05)
    sigma_a ~ HalfNormal(1); sigma_b ~ HalfNormal(0.05); sigma_y ~ HalfNormal(1)

Annual effect per treated unit (posterior draws)::

    sum_{k=0..3} exp(a_i + b_i k + gamma post_k + sigma_y^2 / 2) * (1 - exp(-delta post_k))
