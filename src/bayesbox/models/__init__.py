"""Models are folders, not an API.

Each model folder contains

* ``card.md``  – model card: YAML front matter (question, estimand, assumptions,
  fails_when, ...) followed by free text. The report renders it.
* ``model.py`` – ``fit(panel, *, draws, seed) -> ModelResult``. Short and readable,
  meant to be copied and changed (``bayesbox new my_model --from best_did``).

All models report the same quantity so they can be compared: the **annual effect
per treated unit** in outcome units (first 4 periods after entry), positive =
reduction of the outcome (e.g. savings).
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BUILTIN_DIR = Path(__file__).parent


@dataclass
class ModelResult:
    name: str
    effect_draws: np.ndarray | None  # annual effect per treated unit, positive = reduction
    details: pd.DataFrame | None = None  # e.g. effects by event time
    diagnostics: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Card:
    meta: dict
    body: str

    @classmethod
    def read(cls, path: Path) -> "Card":
        text = path.read_text(encoding="utf-8")
        _, front, body = text.split("---", 2)
        return cls(yaml.safe_load(front), body.strip())


@dataclass
class Model:
    name: str
    card: Card
    fit: callable


def available(models_dir: str | Path | None = None) -> list[str]:
    dirs = [BUILTIN_DIR] + ([Path(models_dir)] if models_dir else [])
    return sorted({p.parent.name for d in dirs for p in d.glob("*/card.md")})


def load(name: str, models_dir: str | Path | None = None) -> Model:
    """Load a model by folder name; a local ``models_dir`` takes precedence."""
    if models_dir and (Path(models_dir) / name / "model.py").exists():
        folder = Path(models_dir) / name
        spec = importlib.util.spec_from_file_location(f"bayesbox_local_{name}", folder / "model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        folder = BUILTIN_DIR / name
        module = importlib.import_module(f"bayesbox.models.{name}.model")

    def fit(panel, **kwargs) -> ModelResult:
        result = module.fit(panel, **kwargs)
        result.name = name  # copied models keep their folder name in reports
        return result

    return Model(name=name, card=Card.read(folder / "card.md"), fit=fit)
