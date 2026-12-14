---
title: Bayesian DiD on change scores (BEST)
source: own (PyMC), after Kruschke (2013)
question: >
  Did the outcome change differently in the treated group than in the control
  group between the baseline and the first year after entry?
estimand: >
  Difference in the typical per-period change (first year after entry minus
  baseline), times 4 periods. Positive = the treated group's outcome fell
  relative to the control group.
assumptions:
  - Parallel trends - without the intervention both groups would have changed by the same amount.
  - Each unit is summarised by two means; the time course within baseline and follow-up is ignored.
  - Changes follow a Student-t distribution per group (robust to extreme units).
fails_when:
  - The groups follow different trends already in the baseline - the trend difference is read as an effect.
  - Units enter after an outcome peak (regression to the mean) - the drop after the peak is read as an effect.
  - Changes are strongly skewed - the t location is then not the mean, so the euro figure is off.
failure_scenario: trend-gap-null
---

The fastest model of the toolbox and the one closest to how claims like
"we save 1,000 euro per person and year" are usually computed: compare the
change in the treated group with the change in the control group.

It answers the question with full posterior uncertainty, but it cannot tell
whether its main assumption, parallel trends, holds. It gives no warning in
the failure scenarios. Use it as the baseline that other models are compared to.

Model (g = group)::

    change_i ~ StudentT(nu, mu_g, sigma_g)
    mu_g     ~ Normal(mean(change), 10 * sd(change))
    sigma_g  ~ Uniform(sd / 1000, sd * 1000)
    nu - 1   ~ Exponential(1 / 29)
    effect   = 4 * (mu_control - mu_treated)
