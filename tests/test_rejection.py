import unittest

from rejection import RejectionPolicy


class RejectionTests(unittest.TestCase):
    def test_both_boundaries_are_inclusive(self):
        policy = RejectionPolicy(score_threshold=0.25, margin_threshold=0.05)
        self.assertTrue(policy.accepts(0.25, 0.05))
        self.assertTrue(policy.accepts(0.30, 0.08))

    def test_either_shortfall_rejects(self):
        policy = RejectionPolicy(score_threshold=0.25, margin_threshold=0.05)
        self.assertFalse(policy.accepts(0.249999, 0.10))
        self.assertFalse(policy.accepts(0.35, 0.049999))

    def test_score_only_ignores_margin(self):
        policy = RejectionPolicy(score_threshold=0.25)
        self.assertTrue(policy.accepts(0.25, 0.0))
        self.assertFalse(policy.accepts(0.249999, 0.20))

    def test_always_return_has_no_threshold(self):
        self.assertTrue(RejectionPolicy().accepts(-0.5, 0.0))

    def test_schema_and_decision_use_the_unrounded_score(self):
        best = {"video_id": "clip", "time_s": 2.5, "score": 0.25, "s_top": 0.2499999, "margin": 0.08}
        rejected = RejectionPolicy(score_threshold=0.25).answer("q", best)
        self.assertEqual(rejected, {"id": "q", "status": "NOT_FOUND"})
        found = RejectionPolicy(score_threshold=0.24).answer("q", best)
        self.assertEqual(found, {"id": "q", "status": "FOUND", "video_id": "clip", "time_s": 2.5, "score": 0.25})
