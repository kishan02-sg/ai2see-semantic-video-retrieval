import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DEFAULT_THRESHOLDS = Path(__file__).with_name("rejection_thresholds.json")
DEFAULT_RULE = "mean-2s"
RUNTIME_RULES = {
    "always": (),
    "score-only": ("s_top",),
    "margin-only": ("margin",),
    "score-margin": ("s_top", "margin"),
    "score-or-margin": ("s_top", "margin"),
    "mean-2s": ("mean_2s",),
}
THRESHOLD_KEYS = {"s_top": "score_threshold", "margin": "margin_threshold", "mean_2s": "mean_2s_threshold"}


def window_mask(videos, times, peak, radius):
    return (videos == videos[peak]) & (np.abs(times - times[peak]) <= radius + 1e-9)


def temporal_mean(scores, videos, times, peak, radius=2):
    mask = window_mask(videos, times, peak, radius)
    return float(scores[mask].mean(dtype=np.float64))


@dataclass(frozen=True)
class RejectionPolicy:
    score_threshold: float | None = None
    margin_threshold: float | None = None
    mean_2s_threshold: float | None = None
    use_or: bool = False

    def accepts(self, s_top, margin, mean_2s=None):
        if self.mean_2s_threshold is not None and mean_2s is None:
            raise ValueError("Two-second support required for this rule")
        checks = (
            value >= threshold
            for value, threshold in (
                (s_top, self.score_threshold),
                (margin, self.margin_threshold),
                (mean_2s, self.mean_2s_threshold),
            )
            if threshold is not None
        )
        return any(checks) if self.use_or else all(checks)

    def answer(self, query_id, best):
        if not self.accepts(best["s_top"], best["margin"], best.get("mean_2s")):
            return {"id": query_id, "status": "NOT_FOUND"}
        return {
            "id": query_id,
            "status": "FOUND",
            "video_id": best["video_id"],
            "time_s": best["time_s"],
            "score": best["score"],
        }


def load_policy(name, thresholds_path):
    if name == "always":
        return RejectionPolicy()
    settings = json.loads(thresholds_path.read_text(encoding="utf-8-sig"))
    try:
        keys = [THRESHOLD_KEYS[feature] for feature in RUNTIME_RULES[name]]
        values = {key: settings[name][key] for key in keys}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("Thresholds must be finite")
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid thresholds for {name}") from error
    return RejectionPolicy(**values, use_or=name == "score-or-margin")
