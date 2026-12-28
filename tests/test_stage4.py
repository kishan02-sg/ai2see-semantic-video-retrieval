import json
import unittest
from pathlib import Path

from rejection import DEFAULT_RULE, DEFAULT_THRESHOLDS, load_policy


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "stage4"


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


class SubmissionTests(unittest.TestCase):
    def test_frozen_baseline_and_cache_parity(self):
        baseline = read("baseline.json")
        self.assertEqual(baseline[:20], read("../stage3/answers.json"))
        self.assertEqual(read("search-single.json")["answers"], baseline)
        final = read("../../answers.json")
        self.assertEqual(read("search-uncached.json")["answers"], final)
        self.assertEqual(read("search-cached.json")["answers"], final)
        self.assertEqual(len({row["id"] for row in final}), 24)

    def test_evidence_and_review_match_submission(self):
        policy = load_policy(DEFAULT_RULE, DEFAULT_THRESHOLDS)
        for item, baseline, evidence, answer in zip(
            read("review.json"), read("baseline.json"), read("details.json"), read("../../answers.json"),
            strict=True,
        ):
            self.assertEqual(item["baseline"], baseline)
            self.assertEqual(item["stage4"], answer)
            self.assertEqual(evidence["id"], answer["id"])
            self.assertEqual(evidence["status"], answer["status"])
            if "events" not in evidence:
                self.assertEqual(answer, baseline)
                continue
            a, b = evidence["events"]
            self.assertEqual(item["events_s"], [a["time_s"], b["time_s"]])
            if not evidence["ordered_pair"]:
                self.assertEqual(answer, {"id": item["id"], "status": "NOT_FOUND"})
                continue
            self.assertEqual(a["video_id"], b["video_id"])
            self.assertLessEqual(a["end_s"], b["start_s"])
            for event in (a, b):
                self.assertGreaterEqual(event["mean_2s"], policy.mean_2s_threshold)
            target = evidence["events"][evidence["target_event"] - 1]
            self.assertEqual(answer, {
                "id": item["id"], "status": "FOUND", "video_id": target["video_id"],
                "time_s": round(target["time_s"], 3), "score": round(min(a["score"], b["score"]), 6),
            })
