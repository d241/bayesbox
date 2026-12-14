"""One HTML report for any set of models and runs.

A *run* is one dataset (a simulation scenario or real data) analysed with several
models. The report shows, per run, the models side by side on the same quantity,
and once at the end the model cards: question, assumptions, and when the model fails.
"""

from __future__ import annotations

import html
import io
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bayesbox.contract import ContractReport
from bayesbox.models import Model, ModelResult

COLORS = ["#257de0", "#f47230", "#00a888", "#6a4ce2", "#ec4647"]


@dataclass
class Run:
    title: str
    results: list[ModelResult]
    truth: float | None = None  # known true annual effect (simulations only)
    contract: ContractReport | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)


def _svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    s = buf.getvalue()
    return s[s.index("<svg"):]


def _fmt(x: float, unit: str) -> str:
    return f"{x:,.0f}{unit}".replace(",", " ")


def _interval_plot(run: Run, names: list[str], claim: float | None, unit: str) -> str:
    rows = [r for r in run.results if r.effect_draws is not None]
    if not rows:
        return ""
    fig, ax = plt.subplots(figsize=(6.4, 0.7 + 0.6 * len(rows)))
    for i, r in enumerate(rows):
        q = np.quantile(r.effect_draws, [0.05, 0.25, 0.5, 0.75, 0.95])
        y = len(rows) - 1 - i
        c = COLORS[names.index(r.name) % len(COLORS)]
        ax.hlines(y, q[0], q[4], color=c, lw=1.5)
        ax.hlines(y, q[1], q[3], color=c, lw=5)
        ax.plot(q[2], y, "o", color=c, mec="white", ms=7)
    ax.set_yticks(range(len(rows)), [r.name for r in reversed(rows)])
    ax.axvline(0, color="#999999", lw=0.8)
    if run.truth is not None:
        ax.axvline(run.truth, color="#191919", ls="--", lw=1)
        ax.annotate("truth", (run.truth, len(rows) - 0.5), fontsize=8, ha="left", xytext=(3, 0),
                    textcoords="offset points")
    if claim is not None:
        ax.axvline(claim, color="#ec4647", ls=":", lw=1.2)
        ax.annotate("claim", (claim, len(rows) - 0.5), fontsize=8, ha="left", xytext=(3, 0),
                    textcoords="offset points", color="#ec4647")
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlabel(f"Annual effect per treated unit{(' (' + unit.strip() + ')') if unit else ''}, positive = reduction")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6")
    return _svg(fig)


def _table(run: Run, claim: float | None, unit: str) -> str:
    head = "<tr><th>Model</th><th>Median<br><small>90 % interval</small></th><th>P(&gt; 0)</th>"
    head += f"<th>P(&ge; claim)</th>" if claim is not None else ""
    head += "</tr>"
    body = []
    for r in run.results:
        if r.effect_draws is None:
            cells = "<td>–</td><td>–</td>" + ("<td>–</td>" if claim is not None else "")
        else:
            d = r.effect_draws
            lo, med, hi = np.quantile(d, [0.05, 0.5, 0.95])
            cells = f"<td>{_fmt(med, unit)}<br><small>{_fmt(lo, unit)} – {_fmt(hi, unit)}</small></td>"
            cells += f"<td>{(d > 0).mean():.0%}</td>"
            if claim is not None:
                cells += f"<td>{(d >= claim).mean():.0%}</td>"
        body.append(f"<tr><td><b>{html.escape(r.name)}</b></td>{cells}</tr>")
    warns = "".join(f"<li><b>{html.escape(r.name)}:</b> {html.escape(w)}</li>" for r in run.results for w in r.warnings)
    warn_html = f"<ul class='w'>{warns}</ul>" if warns else "<p class='note'>No model warnings.</p>"
    return f"<div class='tw'><table>{head}{''.join(body)}</table></div>{warn_html}"


def _card(model: Model) -> str:
    m = model.card.meta

    def ul(items):
        return "<ul>" + "".join(f"<li>{html.escape(str(i))}</li>" for i in items) + "</ul>"

    return f"""<section class="card"><h3>{html.escape(model.name)} · {html.escape(m.get('title', ''))}</h3>
<p class="src">{html.escape(m.get('source', ''))}</p>
<p><b>Question.</b> {html.escape(m.get('question', ''))}</p>
<p><b>Estimand.</b> {html.escape(m.get('estimand', ''))}</p>
<p><b>Assumptions</b></p>{ul(m.get('assumptions', []))}
<p><b>Fails when</b></p>{ul(m.get('fails_when', []))}
<details><summary>More</summary><pre>{html.escape(model.card.body)}</pre></details></section>"""


def render(runs: list[Run], models: list[Model], *, title: str, intro: str = "",
           claim: float | None = None, unit: str = "") -> str:
    names = [m.name for m in models]
    parts = []
    for run in runs:
        meta = ""
        if run.truth is not None:
            meta += f"<p class='note'>True effect: <b>{_fmt(run.truth, unit)}</b></p>"
        if run.contract is not None:
            meta += "<p class='note'>" + "<br>".join(html.escape(x) for x in run.contract.lines()) + "</p>"
        details = ""
        for r in run.results:
            if r.details is not None:
                diag = "".join(f"<br>{html.escape(k)}: {html.escape(str(v))}" for k, v in r.diagnostics.items())
                details += (f"<details><summary>{html.escape(r.name)}: details</summary>"
                            f"<div class='tw'>{r.details.round(1).to_html(index=False, border=0)}</div>"
                            f"<p class='note'>{diag}</p></details>")
        parts.append(
            f"<section><h2>{html.escape(run.title)}</h2>{('<p>' + html.escape(run.note) + '</p>') if run.note else ''}"
            f"{meta}{_interval_plot(run, names, claim, unit)}{_table(run, claim, unit)}{details}</section>"
        )
    cards = "".join(_card(m) for m in models)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font:16px/1.5 system-ui,-apple-system,sans-serif;color:#191919;background:#fff;margin:0}}
main{{max-width:760px;margin:0 auto;padding:16px}}
h1{{font-size:1.5em;line-height:1.2}} h2{{font-size:1.2em;margin-top:2em;border-top:1px solid #e6e6e6;padding-top:1em}}
h3{{font-size:1.05em}} svg{{width:100%;height:auto}}
.note,.src,small{{color:#666;font-size:.9em}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;font-size:.9em;width:100%}}
td,th{{padding:6px;border-bottom:1px solid #e6e6e6;text-align:left;vertical-align:top}}
ul.w{{color:#a35200;font-size:.92em}}
.card{{border:1px solid #e6e6e6;border-radius:8px;padding:4px 14px;margin:12px 0}}
pre{{white-space:pre-wrap;font-size:.85em;background:#f6f6f6;padding:8px;border-radius:6px}}
</style></head><body><main>
<h1>{html.escape(title)}</h1>
{intro}
{''.join(parts)}
<h2>Model cards</h2>
<p class="note">Every model answers a slightly different question under different assumptions.
Differences between models in the same run show which assumption matters.</p>
{cards}
<p class="note">Generated with bayesbox.</p>
</main></body></html>"""
