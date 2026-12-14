# bayesbox

A toolbox for the Bayesian workflow: base models you can **change**, simulation scenarios with a known truth, and one report that puts models side by side together with what each of them assumes.

Most libraries hide the model behind an API. The Bayesian workflow (Gelman et al. 2020) needs the opposite: models are written down, checked against simulated data, criticised and changed. bayesbox keeps the stable parts in a small package and the models as short, readable folders.

| Stable (package) | Meant to change (model folders) |
| --- | --- |
| data contract and adapters | `card.md` – question, estimand, assumptions, when it fails |
| simulation scenarios with known truth | `model.py` – one `fit()` function |
| report: models side by side, model cards | copy with `bayesbox new my_model --from best_did` |

Established methods come from [CausalPy](https://github.com/pymc-labs/CausalPy) (PyMC Labs); bayesbox adds the workflow around them: scenarios that show when a method fails, a common estimand, and model cards in every report.

## First use case: did the programme save money?

Claims like *"the programme saves 1,000 euro per person and year"* are usually a difference-in-differences (DiD) estimate. Its key assumption is parallel trends. `examples/monitoring/compare_models.py` runs three models on four simulated scenarios:

| Scenario | best_did (naive DiD, BEST) | staggered_did (CausalPy) | trend_diff (own) |
| --- | --- | --- | --- |
| parallel trends, no effect | covers 0 | covers 0 | covers 0 |
| parallel trends, real effect | covers the truth | covers the truth | covers the truth |
| treated grow slower, no effect | finds savings, **no warning** | finds savings, **warns** | **covers 0** |
| peak before entry, no effect | finds savings, **no warning** | finds savings, **warns** | finds savings (wrong warning) |

The naive DiD fails silently, the staggered DiD fails but tells you, and the model with group-specific trends handles the trend gap at the price of wider intervals. None of them handles the peak before entry: that needs its own model (next on the roadmap).

## Models

| Model | Source | Question |
| --- | --- | --- |
| `best_did` | own (PyMC), after Kruschke 2013 | Did the change from baseline to year 1 differ between groups? |
| `staggered_did` | CausalPy | How large is the effect per period after entry, with staggered entry? |
| `trend_diff` | own (PyMC) | Did growth slow down relative to each group's own trend? (prior `TAU` = belief in parallel trends) |

All models report the same quantity: the **annual effect per treated unit** (first 4 periods after entry) in outcome units, positive = reduction.

## Data contract

One row per unit and period (`bayesbox/contract.py`):

| Column | Meaning |
| --- | --- |
| `unit` | identifier (pseudonymised) |
| `group` | 1 = treated, 0 = control (constant per unit) |
| `entry_period` | period of (pseudo-)entry, consecutive integers (`quarter_to_int("2025Q3")`) |
| `period` | period of the observation |
| `outcome` | outcome in the period, ≥ 0 |

A period with zero outcome is a row with `outcome = 0`; a missing row means *unknown*. Units need a complete baseline (4 periods before entry). `validate()` checks all of this and reports it.

## Usage

```bash
pip install -e ".[fast]"          # Python >= 3.12; fast = nutpie sampler

bayesbox simulate test.parquet --scenario trend-gap-null   # test data in the contract format
bayesbox run test.parquet --claim 1000 --unit " EUR" --out output/report.html
bayesbox run export.parquet --as-of 8101                  # only what is known before a period
bayesbox new my_did --from best_did --dir models          # copy a model to change it
bayesbox run export.parquet --models best_did,my_did --models-dir models
```

## Working with sensitive data

The repository contains code, simulated data and documentation only.

* `data/`, `output/` and data file types are in `.gitignore`.
* The pre-commit hook (`pre-commit install`) refuses commits of data files.
* Reports show aggregated results only.

## Development

```bash
pip install -e ".[dev,fast]"
pytest            # fast tests
pytest -m slow    # also fits CausalPy models (minutes)
```

## Roadmap

* a model for selection after a peak (separate last baseline period)
* sensitivity analysis over `TAU` in `trend_diff`
* calibration over many simulated datasets (how often does a model raise a false alarm?)
* monitoring over reporting dates (how the posterior sharpens as cohorts come in)
* a public real-data example (Illinois Workplace Wellness Study)

## License

MIT
