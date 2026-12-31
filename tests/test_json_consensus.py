"""Unit and seeded property tests for json_consensus."""

from __future__ import annotations

import random
import unittest

from grok_consensus.consensus import json_consensus


class JsonConsensusUnitTests(unittest.TestCase):
    def test_requires_two_responses(self) -> None:
        with self.assertRaises(ValueError):
            json_consensus([{"a": 1}])

    def test_exact_agreement(self) -> None:
        report = json_consensus(
            [
                {"model": "grok-4", "json": {"ok": True, "n": 3, "name": "alpha"}},
                {"model": "peer", "json": {"ok": True, "n": 3, "name": "alpha"}},
            ]
        )
        self.assertTrue(report["quorum_passed"])
        self.assertEqual(report["consensus_value"]["n"], 3)
        self.assertEqual(report["disputed_fields"], [])
        self.assertEqual(report["agreement_ratio"], 1.0)

    def test_bool_vs_int_trap(self) -> None:
        report = json_consensus(
            [
                {"model": "a", "json": {"flag": True}},
                {"model": "b", "json": {"flag": 1}},
            ]
        )
        self.assertFalse(report["quorum_passed"])
        self.assertEqual(report["disputed_fields"][0]["field"], "flag")
        self.assertEqual(report["disputed_fields"][0]["reason"], "type_mismatch")

    def test_false_vs_zero_trap(self) -> None:
        report = json_consensus([{"flag": False}, {"flag": 0}])
        self.assertFalse(report["quorum_passed"])

    def test_nan_rejected(self) -> None:
        report = json_consensus(
            [
                {"model": "a", "json": {"x": float("nan")}},
                {"model": "b", "json": {"x": float("nan")}},
            ]
        )
        self.assertFalse(report["quorum_passed"])
        self.assertEqual(report["disputed_fields"][0]["reason"], "non_finite")

    def test_inf_rejected(self) -> None:
        report = json_consensus(
            [
                {"model": "a", "json": {"x": float("inf")}},
                {"model": "b", "json": {"x": 1.0}},
            ]
        )
        self.assertFalse(report["quorum_passed"])
        self.assertEqual(report["disputed_fields"][0]["reason"], "non_finite")

    def test_numeric_tolerance_inclusive_boundary(self) -> None:
        report = json_consensus(
            [{"x": 1.0}, {"x": 1.0 + 1e-6}],
            numeric_tol=1e-6,
        )
        self.assertTrue(report["quorum_passed"])
        self.assertIn("x", report["agreed_fields"])

    def test_numeric_tolerance_outside_boundary(self) -> None:
        report = json_consensus(
            [{"x": 1.0}, {"x": 1.0 + 1e-6 + 1e-12}],
            numeric_tol=1e-6,
        )
        self.assertFalse(report["quorum_passed"])

    def test_set_agreement_for_lists(self) -> None:
        report = json_consensus(
            [
                {"model": "a", "json": {"ids": [3, 1, 2]}},
                {"model": "b", "json": {"ids": [1, 2, 3]}},
            ]
        )
        self.assertTrue(report["quorum_passed"])
        self.assertEqual(sorted(report["consensus_value"]["ids"]), [1, 2, 3])

    def test_nested_fields(self) -> None:
        report = json_consensus(
            [
                {"model": "a", "json": {"player": {"id": 7, "ok": True}}},
                {"model": "b", "json": {"player": {"id": 7, "ok": True}}},
            ]
        )
        self.assertTrue(report["quorum_passed"])
        self.assertIn("player.id", report["agreed_fields"])
        self.assertEqual(report["consensus_value"]["player"]["id"], 7)

    def test_quorum_majority_of_three(self) -> None:
        report = json_consensus(
            [
                {"model": "a", "json": {"n": 4}},
                {"model": "b", "json": {"n": 4}},
                {"model": "c", "json": {"n": 5}},
            ],
            quorum=2,
        )
        self.assertTrue(report["quorum_passed"])
        self.assertEqual(report["consensus_value"]["n"], 4)
        self.assertEqual(report["field_reports"][0]["agreement_count"], 2)

    def test_quorum_unanimous_default_fails_on_split(self) -> None:
        report = json_consensus(
            [
                {"model": "a", "json": {"n": 4}},
                {"model": "b", "json": {"n": 4}},
                {"model": "c", "json": {"n": 5}},
            ]
        )
        self.assertFalse(report["quorum_passed"])
        self.assertEqual(report["quorum"], 3)

    def test_float_quorum_ratio(self) -> None:
        report = json_consensus(
            [{"n": 1}, {"n": 1}, {"n": 2}],
            quorum=0.66,
        )
        self.assertEqual(report["quorum"], 2)
        self.assertTrue(report["quorum_passed"])

    def test_missing_field_fail_closed(self) -> None:
        report = json_consensus(
            [
                {"model": "a", "json": {"a": 1, "b": 2}},
                {"model": "b", "json": {"a": 1}},
            ]
        )
        self.assertFalse(report["quorum_passed"])
        fields = {item["field"] for item in report["disputed_fields"]}
        self.assertIn("b", fields)

    def test_int_and_float_numeric_agree(self) -> None:
        report = json_consensus([{"n": 1}, {"n": 1.0}])
        self.assertTrue(report["quorum_passed"])


class JsonConsensusPropertyTests(unittest.TestCase):
    def test_seeded_fuzz_at_least_200_trials(self) -> None:
        rng = random.Random(20261231)
        trials = 240
        for trial in range(trials):
            payload = _random_payload(rng, depth=0)
            twin = _clone_with_numeric_jitter(payload, rng, jitter=5e-7)
            report = json_consensus(
                [
                    {"model": "m1", "json": payload},
                    {"model": "m0", "json": twin},
                ],
                numeric_tol=1e-6,
            )
            self.assertTrue(
                report["quorum_passed"],
                msg=f"trial {trial} expected agreement for jittered twin: {report['disputed_fields']}",
            )

            if trial % 3 == 0:
                trapped = _clone(payload)
                _inject_bool_int_trap(trapped, rng)
                if trapped != payload:
                    bad = json_consensus(
                        [{"model": "m1", "json": payload}, {"model": "m2", "json": trapped}]
                    )
                    # If a bool was replaced by 0/1, consensus must fail closed.
                    if _contains_bool(payload) and not _contains_bool(trapped):
                        self.assertFalse(bad["quorum_passed"], msg=f"bool/int trap missed on trial {trial}")

            if trial % 5 == 0:
                poisoned = _clone(payload)
                _inject_non_finite(poisoned)
                bad = json_consensus(
                    [{"model": "m1", "json": payload}, {"model": "m2", "json": poisoned}]
                )
                self.assertFalse(bad["quorum_passed"], msg=f"NaN/Inf not rejected on trial {trial}")

            shuffled = json_consensus(
                [
                    {"model": "m0", "json": twin},
                    {"model": "m1", "json": payload},
                ],
                numeric_tol=1e-6,
            )
            self.assertEqual(shuffled["quorum_passed"], report["quorum_passed"])
            self.assertEqual(shuffled["agreement_ratio"], report["agreement_ratio"])

        self.assertGreaterEqual(trials, 200)


def _random_payload(rng: random.Random, depth: int) -> dict:
    keys = ["alpha", "beta", "gamma", "delta"]
    rng.shuffle(keys)
    size = rng.randint(1, 3)
    out = {}
    for key in keys[:size]:
        kind = rng.choice(["int", "float", "bool", "str", "list", "nested"] if depth < 1 else ["int", "float", "bool", "str"])
        if kind == "int":
            out[key] = rng.randint(-20, 20)
        elif kind == "float":
            out[key] = rng.uniform(-10, 10)
        elif kind == "bool":
            out[key] = rng.choice([True, False])
        elif kind == "str":
            out[key] = rng.choice(["red", "blue", "green"])
        elif kind == "list":
            out[key] = [rng.randint(0, 5) for _ in range(rng.randint(0, 4))]
        else:
            out[key] = _random_payload(rng, depth + 1)
    return out


def _clone(value):
    if isinstance(value, dict):
        return {k: _clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone(v) for v in value]
    return value


def _clone_with_numeric_jitter(value, rng: random.Random, jitter: float):
    if isinstance(value, dict):
        return {k: _clone_with_numeric_jitter(v, rng, jitter) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_with_numeric_jitter(v, rng, jitter) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        delta = rng.uniform(-jitter, jitter)
        return value + delta
    return value


def _contains_bool(value) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, dict):
        return any(_contains_bool(v) for v in value.values())
    if isinstance(value, list):
        return any(_contains_bool(v) for v in value)
    return False


def _inject_bool_int_trap(value, rng: random.Random) -> bool:
    if isinstance(value, dict):
        keys = list(value)
        rng.shuffle(keys)
        for key in keys:
            if isinstance(value[key], bool):
                value[key] = 1 if value[key] else 0
                return True
            if _inject_bool_int_trap(value[key], rng):
                return True
    elif isinstance(value, list):
        for i, item in enumerate(value):
            if isinstance(item, bool):
                value[i] = 1 if item else 0
                return True
            if _inject_bool_int_trap(item, rng):
                return True
    return False


def _inject_non_finite(value) -> bool:
    if isinstance(value, dict):
        for key in list(value):
            current = value[key]
            if isinstance(current, bool):
                continue
            if isinstance(current, (int, float)):
                value[key] = float("nan") if hash(key) % 2 == 0 else float("inf")
                return True
            if isinstance(current, (dict, list)) and _inject_non_finite(current):
                return True
        value["poison"] = float("nan")
        return True
    if isinstance(value, list):
        for i, item in enumerate(value):
            if isinstance(item, bool):
                continue
            if isinstance(item, (int, float)):
                value[i] = float("inf")
                return True
            if isinstance(item, (dict, list)) and _inject_non_finite(item):
                return True
        value.append(float("nan"))
        return True
    return False


if __name__ == "__main__":
    unittest.main()
