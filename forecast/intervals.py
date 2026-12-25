"""Split-conformal intervals, and the one path from an issue time to a full forecast."""

from dataclasses import dataclass
from math import fsum

from .history import DAY, FEATURES, HOUR, History
from .model import Model

BASELINES = {"previous_hour": "previous_hour", "previous_day": "seasonal", "previous_week": "previous_week"}
LEVEL = FEATURES.index("mean_24h")


@dataclass(frozen=True)
class Intervals:
    """How wrong one model was on hours after its training data; valid for issue times from `end` on."""
    start: int
    end: int
    hours: int
    coverage: int  # Nominal, in whole percent, so the rank below is exact integer arithmetic.
    quantile: float  # Half the width, in multiples of `scale`.
    error_share: tuple[float, ...] | None  # By UTC hour; None gives every hour the same width.

    @classmethod
    def calibrate(cls, model: Model, history: History, end: int, coverage: int, scaled: bool = True) -> "Intervals":
        """Score hours from the training cutoff whose labels were final by `end`, then take a high quantile."""
        if not 0 < coverage < 100:
            raise ValueError("coverage must be a whole percentage between 1 and 99")
        origins = history.mature_origins(model.training_cutoff, end)
        rank = -(-(len(origins) + 1) * coverage // 100)  # ceil((n + 1) * coverage)
        if rank > len(origins):
            raise ValueError(f"{len(origins)} calibration hours are too few for {coverage}% intervals")
        share = training_error_share(model, history) if scaled else None
        scores = sorted(abs(model.forecast(history, t)["prediction"] - history.label(t, end)) / scale(share, history, t)
                        for t in origins)
        return cls(model.training_cutoff, end, len(origins), coverage, scores[rank - 1], share)

    def half_width(self, history: History, origin: int) -> float:
        return self.quantile * scale(self.error_share, history, origin)


def training_error_share(model: Model, history: History) -> tuple[float, ...]:
    """The model's mean absolute training error at each UTC hour, as a share of mean demand over the last day."""
    if model.training_start < history.start + DAY:
        raise ValueError("sizing intervals needs the model's training hours, which this snapshot does not cover")
    errors: list[list[float]] = [[] for _ in range(24)]
    levels: list[list[float]] = [[] for _ in range(24)]
    for t in range(model.training_start, model.last_training_origin + HOUR, HOUR):
        x = history.features(t)
        errors[t // HOUR % 24].append(abs(model.predict(x) - history.label(t, model.training_cutoff)))
        levels[t // HOUR % 24].append(x[LEVEL])
    return tuple(fsum(e) / total if (total := fsum(level)) else 0.0 for e, level in zip(errors, levels, strict=True))


def scale(share: tuple[float, ...] | None, history: History, origin: int) -> float:
    """The error to expect at this hour given recent demand, plus one unit so that no hour looks certain."""
    return 1.0 if share is None else 1.0 + share[origin // HOUR % 24] * history.features(origin)[LEVEL]


def issue(model: Model, intervals: Intervals | None, history: History, origin: int) -> dict:
    """The backtest and the service both forecast through here, so they cannot drift apart."""
    row = {**model.forecast(history, origin), "previous_hour": history.lagged(origin, HOUR),
           "previous_week": history.lagged(origin, 7 * DAY), "lower": None, "upper": None}
    # Before intervals.end, some calibration labels were still in the future of this origin.
    if intervals and origin >= intervals.end:
        half = intervals.half_width(history, origin)
        row["lower"] = max(0.0, row["prediction"] - half)
        row["upper"] = row["prediction"] + half
    return row
