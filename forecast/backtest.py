"""Rolling-origin backtest: refit, calibrate and score each block using only what was known when it began."""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from math import fsum
from pathlib import Path

from .history import HOUR, History
from .intervals import BASELINES, Intervals, issue
from .model import Model, write_json


@dataclass(frozen=True)
class Fold:
    model: Model
    intervals: Intervals
    rows: list[dict]
    single_width: list[dict]  # The same rows, with one interval width for every hour.


def run_fold(history: History, start: int, end: int, calibration_hours: int, nominal: int) -> Fold:
    """Training labels, then calibration labels, then the evaluated block [start, end), with no overlap."""
    model = Model.fit(history, start - calibration_hours * HOUR)
    intervals = Intervals.calibrate(model, history, start, nominal)
    origins = [t for t in history.mature_origins(start, history.through) if t < end]
    if not origins:
        raise ValueError("a block has no final labels in this snapshot")

    def rows(sized: Intervals) -> list[dict]:
        return [{**issue(model, sized, history, t), "actual": history.label(t, history.through)} for t in origins]
    return Fold(model, intervals, rows(intervals),
                rows(Intervals.calibrate(model, history, start, nominal, scaled=False)))


def mae(rows: list[dict], field: str) -> float | None:
    """None if any hour lacks this forecast: the remaining hours would be a different, unfair test set."""
    if any(row[field] is None for row in rows):
        return None
    return fsum(abs(row[field] - row["actual"]) for row in rows) / len(rows)


def coverage(rows: list[dict]) -> float:
    return sum(row["lower"] <= row["actual"] <= row["upper"] for row in rows) / len(rows)


def mean_width(rows: list[dict]) -> float:
    return fsum(row["upper"] - row["lower"] for row in rows) / len(rows)


def coverage_by_utc_hour(rows: list[dict]) -> list[float | None]:
    by_hour = [[row for row in rows if row["origin"] // HOUR % 24 == hour] for hour in range(24)]
    return [coverage(group) if group else None for group in by_hour]


def score(rows: list[dict]) -> dict:
    model = mae(rows, "prediction")
    assert model is not None  # Only a baseline can lack history; the model refuses such hours.
    baselines = {name: mae(rows, field) for name, field in BASELINES.items()}
    return {
        "test_rows": len(rows), "model_mae": model,
        **{f"{name}_mae": value for name, value in baselines.items()},
        "model_loses_to": [name for name, value in baselines.items() if value is not None and value <= model],
        "empirical_coverage": coverage(rows),
        "mean_width": mean_width(rows),
    }


def backtest(events: Path, output: Path, first: int | None, folds: int, step_hours: int,
             calibration_hours: int, nominal: int) -> dict:
    history = History.load(events)
    if min(folds, step_hours, calibration_hours) < 1:
        raise ValueError("folds, step and calibration hours must be positive")
    step = step_hours * HOUR
    if first is None:
        first = history.end - folds * step
    if first + folds * step > history.end:
        raise ValueError("the last block ends after the covered window")
    results = [run_fold(history, start, start + step, calibration_hours, nominal)
               for start in range(first, first + folds * step, step)]
    everything = [row for fold in results for row in fold.rows]
    single_width = [row for fold in results for row in fold.single_width]
    report = {
        "nominal_coverage": nominal / 100,
        "folds": [{
            "block_start": fold.intervals.end, "training_cutoff": fold.model.training_cutoff,
            "training_rows": fold.model.training_rows, "calibration_rows": fold.intervals.hours,
            "quantile": fold.intervals.quantile, **score(fold.rows),
            "single_width": {"empirical_coverage": coverage(fold.single_width), "mean_width": mean_width(fold.single_width)},
        } for fold in results],
        "overall": {
            **score(everything), "coverage_by_utc_hour": coverage_by_utc_hour(everything),
            "single_width": {"empirical_coverage": coverage(single_width), "mean_width": mean_width(single_width),
                             "coverage_by_utc_hour": coverage_by_utc_hour(single_width)},
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "backtest.json", report)
    with (output / "backtest.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in everything:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    return report


def table(report: dict) -> str:
    """Render a report as the Markdown table used in the README."""
    def line(start: str, training: str, s: dict) -> str:
        maes = [s["model_mae"], *(s[f"{name}_mae"] for name in BASELINES)]
        cells = [start, training, f"{s['test_rows']:,}", *("n/a" if v is None else f"{v:.2f}" for v in maes),
                 ", ".join(s["model_loses_to"]).replace("_", " ") or "none",
                 f"{s['empirical_coverage']:.1%}", f"{s['mean_width']:.1f}"]
        return "| " + " | ".join(cells) + " |\n"

    text = ("| Block start (UTC) | Training hours | Test hours | Ridge MAE | Previous hour | Previous day "
            "| Previous week | Ridge loses to | Coverage | Mean width |\n"
            "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|\n")
    for fold in report["folds"]:
        start = datetime.fromtimestamp(fold["block_start"], timezone.utc)
        text += line(f"{start:%Y-%m-%d %H:%M}", f"{fold['training_rows']:,}", fold)
    return text + line("All blocks", "", report["overall"])
