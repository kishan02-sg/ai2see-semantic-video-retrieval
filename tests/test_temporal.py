import unittest

import numpy as np

from rejection import RejectionPolicy
from temporal import Sequence, parse_temporal, sequence_answer


class ParserTests(unittest.TestCase):
    def test_requested_event(self):
        self.assertEqual(parse_temporal("Show X, before Y."), Sequence("X", "Y", 0))
        self.assertEqual(parse_temporal("Find Y AFTER X."), Sequence("X", "Y", 1))
        self.assertEqual(parse_temporal("After X, show Y."), Sequence("X", "Y", 1))
        self.assertEqual(parse_temporal("X then Y"), Sequence("X", "Y", 1))

    def test_location_and_non_temporal(self):
        self.assertEqual(parse_temporal("walk toward a car after someone arrived there"),
                         Sequence("someone arrived at a car", "walk toward a car", 1))
        self.assertIsNone(parse_temporal("Find the person to the left of the car."))
        self.assertIsNone(parse_temporal("Afternoon shadows"))


class SequenceTests(unittest.TestCase):
    def run_pair(self, first, second, *, target=0, videos=None, threshold=0.18):
        videos = np.array(videos if videos is not None else ["clip"] * len(first))
        times = np.arange(len(videos), dtype=float) * 3
        return sequence_answer("id", Sequence("X", "Y", target),
                               [np.array(first), np.array(second)], videos, times,
                               RejectionPolicy(mean_2s_threshold=threshold))

    def test_selected_timestamp_and_bottleneck(self):
        x, y = [0, .9, 0, 0, 0], [0, 0, 0, .8, 0]
        answer, detail = self.run_pair(x, y)
        self.assertEqual(answer, {"id": "id", "status": "FOUND", "video_id": "clip",
                                  "time_s": 3, "score": .8})
        self.assertEqual(detail["gap_s"], 6)
        self.assertEqual(self.run_pair(x, y, target=1)[0]["time_s"], 9)
        self.assertEqual(self.run_pair(y, x)[0], {"id": "id", "status": "NOT_FOUND"})

    def test_missing_or_rejected_event(self):
        for signal in (0, .17):
            answer, evidence = self.run_pair([.8, 0, 0], [0, 0, signal])
            self.assertEqual(answer, {"id": "id", "status": "NOT_FOUND"})
            self.assertFalse(evidence["events"][1]["accepted"])
            self.assertEqual(len(evidence["events"]), 2)

    def test_different_videos(self):
        answer, detail = self.run_pair([.9, 0, 0, 0], [0, 0, .9, 0], videos=["a", "a", "b", "b"])
        self.assertEqual(answer["status"], "NOT_FOUND")
        self.assertIsNone(detail["gap_s"])

    def test_overlapping_and_coincident_events(self):
        x = [0, .9, .8, .8, 0, 0, 0, 0]
        y = [0, 0, .8, .8, .9, 0, 0, 0]
        self.assertEqual(self.run_pair(x, y)[0]["status"], "NOT_FOUND")
        self.assertEqual(self.run_pair(x, x)[0]["status"], "NOT_FOUND")

    def test_touching_intervals_with_distinct_peaks(self):
        answer, detail = self.run_pair([.9, .8, 0, 0, 0], [0, .8, .9, 0, 0])
        self.assertEqual(answer["status"], "FOUND")
        self.assertEqual(detail["gap_s"], 0)

    def test_repeated_event_and_shorter_gap(self):
        x = [.75, 0, .8, 0, 0, 0, .95]
        y = [0, 0, 0, 0, .65, 0, 0]
        # The biggest X is too late. Two valid pairs tie at .65.
        answer, detail = self.run_pair(x, y)
        self.assertEqual(answer["time_s"], 6)
        self.assertEqual(detail["gap_s"], 6)
        self.assertEqual(self.run_pair(y, x, target=1)[0]["time_s"], 18)

    def test_sustained_run_uses_center_and_its_score(self):
        x = [0, .95, .74, .8, 0, 0, 0, 0, 0]
        y = [0, 0, 0, 0, 0, 0, 0, .9, 0]
        answer, _ = self.run_pair(x, y)
        self.assertEqual(answer["time_s"], 6)
        self.assertEqual(answer["score"], .74)

    def test_support_gate_can_reject_a_high_isolated_peak(self):
        x = np.array([.9, 0, 0, 0, 0, 0, 0])
        y = np.array([0, 0, 0, 0, 0, .8, .8])
        answer, detail = sequence_answer("id", Sequence("X", "Y", 0), [x, y],
                                         np.array(["v"] * 7), np.arange(7) * .5,
                                         RejectionPolicy(mean_2s_threshold=.184))
        self.assertFalse(detail["events"][0]["accepted"])
        self.assertTrue(detail["events"][1]["accepted"])
        self.assertEqual(answer["status"], "NOT_FOUND")
