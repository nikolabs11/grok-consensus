"""Unit and seeded property tests for vision_point_consensus."""

from __future__ import annotations

import math
import random
import statistics
import unittest

from grok_consensus.consensus import vision_point_consensus


class VisionConsensusUnitTests(unittest.TestCase):
    def test_requires_two_models(self) -> None:
        with self.assertRaises(ValueError):
            vision_point_consensus({"only": [("ball", 1.0, 2.0)]})

    def test_basic_match_and_centroid(self) -> None:
        report = vision_point_consensus(
            {
                "grok-4": [{"label": "ball", "x": 10.0, "y": 20.0}],
                "peer": [{"label": "ball", "x": 12.0, "y": 20.0}],
            },
            match_radius_px=12.0,
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["matches"]), 1)
        centroid = report["matches"][0]["centroid"]
        self.assertAlmostEqual(centroid["x"], 11.0)
        self.assertAlmostEqual(centroid["y"], 20.0)
        self.assertAlmostEqual(report["median_pixel_error"], 1.0)

    def test_radius_boundary_inclusive(self) -> None:
        report = vision_point_consensus(
            {
                "a": [("ball", 0.0, 0.0)],
                "b": [("ball", 12.0, 0.0)],
            },
            match_radius_px=12.0,
        )
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["matches"]), 1)

    def test_radius_outside_boundary(self) -> None:
        report = vision_point_consensus(
            {
                "a": [("ball", 0.0, 0.0)],
                "b": [("ball", 12.0001, 0.0)],
            },
            match_radius_px=12.0,
        )
        self.assertFalse(report["passed"])
        self.assertEqual(report["matches"], [])
        self.assertEqual(len(report["unmatched"]), 2)

    def test_optimal_assignment_beats_greedy(self) -> None:
        # Closest pair is A2-B1 (dist 1). Greedy would then leave A1-B2 (dist 6).
        # Optimal matching is A1-B1 (dist 3) and A2-B2 (dist 2) within radius 3.5.
        report = vision_point_consensus(
            {
                "a": [("p", 0.0, 0.0), ("p", 4.0, 0.0)],
                "b": [("p", 3.0, 0.0), ("p", 6.0, 0.0)],
            },
            match_radius_px=3.5,
        )
        self.assertTrue(report["passed"], msg=report)
        self.assertEqual(len(report["matches"]), 2)
        xs = sorted(m["centroid"]["x"] for m in report["matches"])
        self.assertAlmostEqual(xs[0], 1.5)
        self.assertAlmostEqual(xs[1], 5.0)

    def test_outlier_rejection(self) -> None:
        report = vision_point_consensus(
            {
                "a": [("ball", 10.0, 10.0), ("ball", 400.0, 400.0)],
                "b": [("ball", 10.5, 10.2)],
            }
        )
        self.assertFalse(report["passed"])
        outliers = [p for p in report["unmatched"] if p["model"] == "a" and p["x"] == 400.0]
        self.assertEqual(len(outliers), 1)
        self.assertLess(report["per_model"]["a"]["precision"], 1.0)

    def test_permutation_invariance_points_and_models(self) -> None:
        base = {
            "zeta": [("ball", 5.0, 5.0), ("player", 20.0, 8.0)],
            "alpha": [("player", 20.4, 8.1), ("ball", 5.2, 4.9)],
        }
        shuffled = {
            "alpha": [("ball", 5.2, 4.9), ("player", 20.4, 8.1)],
            "zeta": [("player", 20.0, 8.0), ("ball", 5.0, 5.0)],
        }
        a = vision_point_consensus(base)
        b = vision_point_consensus(shuffled)
        self.assertEqual(a["passed"], b["passed"])
        self.assertEqual(a["median_pixel_error"], b["median_pixel_error"])
        self.assertEqual(
            [(m["label"], round(m["centroid"]["x"], 9), round(m["centroid"]["y"], 9)) for m in a["matches"]],
            [(m["label"], round(m["centroid"]["x"], 9), round(m["centroid"]["y"], 9)) for m in b["matches"]],
        )

    def test_exact_median_pixel_error_even_count(self) -> None:
        report = vision_point_consensus(
            {
                "a": [("ball", 0.0, 0.0), ("player", 10.0, 0.0)],
                "b": [("ball", 2.0, 0.0), ("player", 14.0, 0.0)],
            }
        )
        # ball errors 1 and 1; player errors 2 and 2; median of [1,1,2,2] = 1.5
        expected = statistics.median([1.0, 1.0, 2.0, 2.0])
        self.assertEqual(report["median_pixel_error"], expected)
        self.assertEqual(expected, 1.5)

    def test_empty_detections_pass(self) -> None:
        report = vision_point_consensus({"a": [], "b": []})
        self.assertTrue(report["passed"])
        self.assertEqual(report["median_pixel_error"], 0.0)
        self.assertEqual(report["per_model"]["a"]["f1"], 1.0)

    def test_three_model_cluster_missed_by_one_reference(self) -> None:
        report = vision_point_consensus(
            {
                "a": [("ball", 0.0, 0.0), ("ball", 30.0, 0.0), ("ball", 60.0, 0.0)],
                "b": [("ball", 0.1, 0.0), ("ball", 30.1, 0.0), ("ball", 90.0, 0.0)],
                "c": [("ball", 0.0, 0.1), ("ball", 30.0, 0.1), ("ball", 90.2, 0.0)],
            },
            quorum=2,
        )
        labels_x = sorted(round(m["centroid"]["x"], 1) for m in report["matches"])
        self.assertIn(90.1, labels_x)
        self.assertEqual(len(report["matches"]), 3)

    def test_rejects_non_finite_coordinates(self) -> None:
        with self.assertRaises(ValueError):
            vision_point_consensus(
                {
                    "a": [("ball", float("nan"), 0.0)],
                    "b": [("ball", 0.0, 0.0)],
                }
            )

    def test_f1_perfect_match(self) -> None:
        report = vision_point_consensus(
            {
                "a": [("ball", 1.0, 1.0)],
                "b": [("ball", 1.0, 1.0)],
            }
        )
        self.assertEqual(report["per_model"]["a"]["precision"], 1.0)
        self.assertEqual(report["per_model"]["a"]["recall"], 1.0)
        self.assertEqual(report["per_model"]["a"]["f1"], 1.0)


class VisionConsensusPropertyTests(unittest.TestCase):
    def test_seeded_fuzz_at_least_200_trials(self) -> None:
        rng = random.Random(424242)
        trials = 220
        for trial in range(trials):
            n_points = rng.randint(1, 5)
            labels = ["ball", "p1", "p2"]
            truth = []
            for i in range(n_points):
                truth.append(
                    (
                        labels[i % len(labels)] + str(i),
                        rng.uniform(0, 200),
                        rng.uniform(0, 200),
                    )
                )
            model_a = []
            model_b = []
            for label, x, y in truth:
                model_a.append((label, x + rng.uniform(-1.5, 1.5), y + rng.uniform(-1.5, 1.5)))
                model_b.append((label, x + rng.uniform(-1.5, 1.5), y + rng.uniform(-1.5, 1.5)))
            rng.shuffle(model_a)
            rng.shuffle(model_b)
            report = vision_point_consensus({"m2": model_b, "m1": model_a}, match_radius_px=12.0)
            self.assertTrue(report["passed"], msg=f"trial {trial} should match jittered truth: {report}")
            self.assertEqual(len(report["matches"]), n_points)

            perm = vision_point_consensus({"m1": list(reversed(model_a)), "m2": model_b}, match_radius_px=12.0)
            self.assertEqual(perm["passed"], report["passed"])
            self.assertAlmostEqual(perm["median_pixel_error"], report["median_pixel_error"])
            self.assertEqual(len(perm["matches"]), len(report["matches"]))

            if trial % 2 == 0:
                outlier = list(model_b) + [("ghost", 1000.0, 1000.0)]
                bad = vision_point_consensus({"m1": model_a, "m2": outlier}, match_radius_px=12.0)
                self.assertFalse(bad["passed"], msg=f"trial {trial} missed outlier")
                self.assertTrue(any(p["label"] == "ghost" for p in bad["unmatched"]))

            # Median equals statistics.median of member-to-centroid errors.
            errors = []
            for match in report["matches"]:
                cx, cy = match["centroid"]["x"], match["centroid"]["y"]
                for member in match["members"]:
                    errors.append(math.hypot(member["x"] - cx, member["y"] - cy))
            expected = statistics.median(errors) if errors else 0.0
            self.assertAlmostEqual(report["median_pixel_error"], expected)

        self.assertGreaterEqual(trials, 200)


if __name__ == "__main__":
    unittest.main()
