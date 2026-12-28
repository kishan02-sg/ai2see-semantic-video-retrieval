import json
import math
from dataclasses import dataclass
from pathlib import Path


DEFAULT_THRESHOLDS = Path(__file__).with_name("rejection_thresholds.json")
RULE_NAMES = ("always", "score-only", "score-margin")


@dataclass(frozen=True)
class RejectionPolicy:
    score_threshold: float | None = None
    margin_threshold: float | None = None

    def accepts(self, s_top, margin):
        return (
            (self.score_threshold is None or s_top >= self.score_threshold)
            and (self.margin_threshold is None or margin >= self.margin_threshold)
        )

    def answer(self, query_id, best):
        if not self.accepts(best["s_top"], best["margin"]):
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
        score = settings[name]["score_threshold"]
        margin = settings[name].get("margin_threshold") if name == "score-margin" else None
        if not math.isfinite(score) or (name == "score-margin" and not math.isfinite(margin)):
            raise ValueError("Thresholds must be finite")
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid thresholds for {name}") from error
    return RejectionPolicy(score, margin)
