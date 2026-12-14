"""Compare a naive Bayesian DiD (BEST), CausalPy's staggered DiD and a DiD with
group-specific trends on scenarios with a known truth.

The question behind it: "The programme saves X euro per person and year."
Which model gets it right, and which assumption makes the difference?

    python examples/monitoring/compare_models.py   # writes comparison.html (~5 min)
"""

from pathlib import Path

from bayesbox import contract, models, report, scenarios

HERE = Path(__file__).parent
RUNS = ["parallel-null", "parallel-effect", "trend-gap-null", "spike-null"]
NOTES = {
    "parallel-null": "Both groups follow the same trend, the programme does nothing.",
    "parallel-effect": "Same trends; after entry the programme halves the outcome growth of treated units.",
    "trend-gap-null": "The programme does nothing, but treated units grow 2 percentage points per period "
                      "slower than controls - before and after entry.",
    "spike-null": "The programme does nothing, but treated units enter right after an outcome peak "
                  "(selection after a spike, regression to the mean).",
}
INTRO = """<p>Claims like <i>"we save 1,000 euro per person and year"</i> are usually a
difference-in-differences estimate. Its key assumption is parallel trends. Here three models
run on simulated panels where the truth is known: 400 treated and 100 control units,
8 cohorts entering one period apart, 4 baseline and 8 follow-up periods, outcome around
1,000 euro per period with +3 % growth per period.</p>
<p>Read each run as: does the interval cover the truth (dashed line), and does the model
warn when its assumption fails?</p>
<p class="note">All runs use the same simulated units and noise (seed 1), only the scenario
changes. This particular dataset drifts upwards by chance, so even without an effect both
models lean positive while their intervals still include 0. One dataset is one draw:
judge models by calibration over many simulated datasets (next step).</p>"""


def main(draws: int = 1000) -> None:
    loaded = [models.load(n) for n in ("best_did", "staggered_did", "trend_diff")]
    runs = []
    for key in RUNS:
        sc = scenarios.PRESETS[key]
        panel, truth = scenarios.simulate(sc, seed=1)
        panel, rep = contract.validate(panel)
        results = []
        for m in loaded:
            print(key, m.name, flush=True)
            results.append(m.fit(panel, draws=draws, seed=1))
        runs.append(report.Run(sc.name, results, truth=truth["annual_effect"], note=NOTES[key]))
    html = report.render(runs, loaded, title="Which DiD model gets the savings right?",
                         intro=INTRO, claim=1000, unit=" €")
    (HERE / "comparison.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
