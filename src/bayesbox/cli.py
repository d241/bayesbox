"""Command line interface.

    bayesbox run DATA [--models best_did,staggered_did] [--claim 1000] [--unit " EUR"]
                      [--as-of PERIOD] [--models-dir DIR] [--out report.html]
    bayesbox simulate OUT --scenario parallel-effect [--seed 1]
    bayesbox new NAME --from best_did [--dir models]
    bayesbox models [--models-dir DIR]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from bayesbox import contract, models, report, scenarios


def _read(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def cmd_run(a) -> None:
    panel = _read(a.data)
    if a.as_of is not None:
        panel = contract.cut_at(panel, a.as_of)
    panel, rep = contract.validate(panel)
    print("\n".join(rep.lines()))
    loaded = [models.load(n, a.models_dir) for n in a.models.split(",")]
    results = []
    for m in loaded:
        print(f"Fitting {m.name} ...")
        results.append(m.fit(panel, draws=a.draws, seed=a.seed))
    title = a.title or f"Analysis of {Path(a.data).name}"
    html = report.render([report.Run(title, results, contract=rep)], loaded,
                         title=title, claim=a.claim, unit=a.unit)
    Path(a.out).write_text(html, encoding="utf-8")
    print(f"Report written to {a.out}")


def cmd_simulate(a) -> None:
    panel, truth = scenarios.simulate(scenarios.PRESETS[a.scenario], seed=a.seed)
    panel.to_csv(a.out, index=False) if a.out.endswith(".csv") else panel.to_parquet(a.out, index=False)
    print(f"{len(panel)} rows written to {a.out}; true annual effect {truth['annual_effect']:.1f}")


def cmd_new(a) -> None:
    src = models.BUILTIN_DIR / a.source
    dst = Path(a.dir) / a.name
    if dst.exists():
        raise SystemExit(f"{dst} already exists")
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    print(f"Copied {a.source} to {dst}. Edit card.md and model.py, then run with --models-dir {a.dir}")


def cmd_models(a) -> None:
    for n in models.available(a.models_dir):
        print(f"{n:16s} {models.load(n, a.models_dir).card.meta.get('title', '')}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="bayesbox")
    sub = p.add_subparsers(required=True)

    r = sub.add_parser("run", help="validate data, fit models, write a report")
    r.add_argument("data")
    r.add_argument("--models", default="best_did,staggered_did")
    r.add_argument("--models-dir")
    r.add_argument("--claim", type=float)
    r.add_argument("--unit", default="")
    r.add_argument("--as-of", type=int, help="only use what is known before this period")
    r.add_argument("--draws", type=int, default=1000)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--title")
    r.add_argument("--out", default="report.html")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("simulate", help="write a simulated panel in the contract format")
    s.add_argument("out")
    s.add_argument("--scenario", default="parallel-effect", choices=sorted(scenarios.PRESETS))
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(func=cmd_simulate)

    n = sub.add_parser("new", help="copy a model folder to change it")
    n.add_argument("name")
    n.add_argument("--from", dest="source", required=True)
    n.add_argument("--dir", default="models")
    n.set_defaults(func=cmd_new)

    m = sub.add_parser("models", help="list available models")
    m.add_argument("--models-dir")
    m.set_defaults(func=cmd_models)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
