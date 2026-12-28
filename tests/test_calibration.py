import json
import unittest
from pathlib import Path

import numpy as np

from rejection import DEFAULT_RULE, DEFAULT_THRESHOLDS, RUNTIME_RULES, RejectionPolicy, load_policy
from scripts.evaluate_rejection import evaluate, read_rows, tune
from scripts.rejection_features import agreement, decompose, support


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "stage3"


def saved(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


class FeatureTests(unittest.TestCase):
    def test_windows_clip_to_video_and_exclude_peak_from_counts(self):
        scores = np.array([0.29, 0.3, 0.29, 0.1, 0.25, 0.26])
        videos = np.array(["A", "B", "B", "B", "B", "B"])
        times = np.array([0, 0, 1, 2, 3, 5])
        features = support(scores, videos, times, 1)
        self.assertAlmostEqual(features["mean_1s"], 0.295)
        self.assertAlmostEqual(features["mean_2s"], 0.69 / 3)
        self.assertEqual(features["count_2s"], 1)
        self.assertAlmostEqual(features["gap_far"], 0.01)
        self.assertAlmostEqual(support(scores[1:], videos[1:], times[1:], 0)["gap_far"], 0.04)

    def test_agreement_requires_both_video_and_time(self):
        scores = {"a": np.array([3, 1, 2]), "b": np.array([1, 3, 2]), "c": np.array([1, 2, 3])}
        stats = agreement(scores, np.array(["A", "A", "B"]), np.array([1, 3, 1]))
        self.assertEqual(stats["video_pairs"], 1)
        self.assertEqual(stats["near_pairs"], 1)

    def test_generic_phrases(self):
        self.assertEqual(decompose("Show a green truck moving toward a gate."), {
            "object": "truck", "attribute": "green truck", "action": "moving toward a gate",
        })


class CalibrationTests(unittest.TestCase):
    def test_mean_boundary_and_missing_signal(self):
        policy = RejectionPolicy(mean_2s_threshold=0.2)
        self.assertTrue(policy.accepts(0.25, 0.0, 0.2))
        self.assertFalse(policy.accepts(0.35, 0.1, 0.1999999))
        with self.assertRaises(ValueError):
            policy.accepts(0.3, 0.1)

    def test_or_and_margin_boundaries(self):
        policy = RejectionPolicy(0.25, 0.05, use_or=True)
        self.assertTrue(policy.accepts(0.25, 0.01))
        self.assertTrue(policy.accepts(0.20, 0.05))
        self.assertFalse(policy.accepts(0.249, 0.049))
        self.assertTrue(RejectionPolicy(margin_threshold=0.05).accepts(-0.1, 0.05))

    def test_balanced_ties_use_correct_answers_then_recall(self):
        rows = [
            {"present": True, "candidate_correct": False, "s_top": 0.1},
            {"present": False, "candidate_correct": False, "s_top": 0.2},
            {"present": True, "candidate_correct": True, "s_top": 0.3},
            {"present": False, "candidate_correct": False, "s_top": 0.4},
        ]
        # All-pass, middle and all-reject tie on balanced accuracy.
        self.assertEqual(tune(rows, "score-only"), {"s_top": 0.25})
        rows[0]["candidate_correct"] = True
        self.assertEqual(tune(rows, "score-only"), {"s_top": -1.0})

    def test_saved_folds_and_full_fit_match_runtime(self):
        rows = read_rows(RESULTS / "features.json", RESULTS / "labels.json", RESULTS / "candidates.json")
        rules = evaluate(rows)
        self.assertEqual(rules, saved("evaluation.json")["rules"])
        for name in RUNTIME_RULES:
            policy = load_policy(name, DEFAULT_THRESHOLDS)
            expected = rules[name]["all_labels_fit"]["queries"]
            for row, result in zip(rows, expected, strict=True):
                found = policy.accepts(row["s_top"], row["margin"], row["mean_2s"])
                self.assertEqual(found, result["status"] == "FOUND", (name, row["id"]))

    def test_submission_preserves_rank_and_schema(self):
        policy = load_policy(DEFAULT_RULE, DEFAULT_THRESHOLDS)
        answers = json.loads((ROOT / "answers.json").read_text(encoding="utf-8"))
        for answer, base, detail, row in zip(answers, saved("baseline.json"), saved("submission.json"),
                                              saved("features.json"), strict=True):
            for key in ("id", "video_id", "time_s", "score"):
                self.assertEqual(detail[key], base[key])
            for key in ("s_top", "margin", "mean_2s"):
                self.assertEqual(detail[key], row[key])
            self.assertEqual(answer, policy.answer(base["id"], detail))
            self.assertEqual(answer["status"], detail["status"])
            self.assertEqual(answer, base if answer["status"] == "FOUND" else
                             {"id": base["id"], "status": "NOT_FOUND"})
