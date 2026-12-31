"""Unit and seeded property tests for audit_consensus."""

from __future__ import annotations

import random
import unittest

from grok_consensus.consensus import audit_consensus


class AuditConsensusUnitTests(unittest.TestCase):
    def test_unanimous_approve_passes(self) -> None:
        report = audit_consensus(
            [
                {"reviewer": "grok-4", "verdict": "APPROVE", "findings": []},
                {"reviewer": "peer", "verdict": "APPROVE", "findings": []},
            ]
        )
        self.assertTrue(report["unanimous"])
        self.assertFalse(report["split"])
        self.assertEqual(report["gate"], "pass")
        self.assertTrue(report["passed"])

    def test_approve_with_nits_is_non_blocking_split(self) -> None:
        report = audit_consensus(
            [
                {
                    "reviewer": "grok-4",
                    "verdict": "APPROVE_WITH_NITS",
                    "findings": [{"severity": "P3", "title": "Rename helper", "path": "a.py"}],
                },
                {"reviewer": "peer", "verdict": "APPROVE", "findings": []},
            ]
        )
        self.assertTrue(report["split"])
        self.assertEqual(report["gate"], "pass")
        self.assertEqual(len(report["findings"]), 1)
        self.assertEqual(report["findings"][0]["reviewer_count"], 1)

    def test_request_changes_holds(self) -> None:
        report = audit_consensus(
            [
                {"reviewer": "grok-4", "verdict": "APPROVE", "findings": []},
                {"reviewer": "peer", "verdict": "REQUEST_CHANGES", "findings": []},
            ]
        )
        self.assertTrue(report["split"])
        self.assertEqual(report["gate"], "hold")
        self.assertIn("request_changes", report["hold_reasons"])

    def test_p0_finding_holds_even_if_approved(self) -> None:
        report = audit_consensus(
            [
                {
                    "reviewer": "grok-4",
                    "verdict": "APPROVE",
                    "findings": [{"severity": "P0", "title": "Auth bypass", "path": "auth.py"}],
                },
                {"reviewer": "peer", "verdict": "APPROVE", "findings": []},
            ]
        )
        self.assertEqual(report["gate"], "hold")
        self.assertIn("blocker_findings", report["hold_reasons"])
        self.assertEqual(report["blocker_agreement"][0]["reviewers"], ["grok-4"])
        self.assertTrue(report["blocker_agreement"][0]["split"])

    def test_deduplicates_findings_across_reviewers(self) -> None:
        report = audit_consensus(
            [
                {
                    "reviewer": "grok-4",
                    "verdict": "APPROVE_WITH_NITS",
                    "findings": [{"severity": "P2", "title": "Missing docstring", "path": "x.py"}],
                },
                {
                    "reviewer": "peer",
                    "verdict": "APPROVE_WITH_NITS",
                    "findings": [{"severity": "p2", "title": "Missing  docstring", "path": "x.py"}],
                },
            ]
        )
        self.assertEqual(len(report["findings"]), 1)
        self.assertEqual(report["findings"][0]["reviewers"], ["grok-4", "peer"])
        self.assertTrue(report["findings"][0]["unanimous"])
        self.assertEqual(report["gate"], "pass")

    def test_severity_escalation_p1_blocks(self) -> None:
        report = audit_consensus(
            [
                {
                    "reviewer": "a",
                    "verdict": "APPROVE_WITH_NITS",
                    "findings": [{"severity": "P1", "title": "Race on write", "path": "db.py"}],
                },
                {"reviewer": "b", "verdict": "APPROVE", "findings": []},
            ]
        )
        self.assertEqual(report["gate"], "hold")
        self.assertEqual(report["blocker_findings"][0]["severity"], "P1")

    def test_custom_fail_on_severity(self) -> None:
        report = audit_consensus(
            [
                {
                    "reviewer": "a",
                    "verdict": "APPROVE",
                    "findings": [{"severity": "P2", "title": "Slow path", "path": "q.py"}],
                },
                {"reviewer": "b", "verdict": "APPROVE", "findings": []},
            ],
            fail_on_severity=("P0", "P1", "P2"),
        )
        self.assertEqual(report["gate"], "hold")

    def test_unknown_verdict_fail_closed(self) -> None:
        report = audit_consensus(
            [
                {"reviewer": "a", "verdict": "MAYBE", "findings": []},
                {"reviewer": "b", "verdict": "APPROVE", "findings": []},
            ]
        )
        self.assertEqual(report["gate"], "hold")
        self.assertTrue(report["invalid_reviews"])

    def test_fewer_than_two_reviews_hold(self) -> None:
        report = audit_consensus([{"reviewer": "a", "verdict": "APPROVE", "findings": []}])
        self.assertEqual(report["gate"], "hold")
        self.assertIn("fewer_than_two_reviews", report["hold_reasons"])

    def test_unanimous_blocker_agreement(self) -> None:
        finding = {"severity": "P0", "title": "Secret logged", "path": "log.py"}
        report = audit_consensus(
            [
                {"reviewer": "grok-4", "verdict": "REQUEST_CHANGES", "findings": [finding]},
                {"reviewer": "peer", "verdict": "REQUEST_CHANGES", "findings": [finding]},
            ]
        )
        self.assertTrue(report["unanimous"])
        self.assertTrue(report["blocker_agreement"][0]["unanimous"])
        self.assertEqual(report["gate"], "hold")


class AuditConsensusPropertyTests(unittest.TestCase):
    def test_seeded_fuzz_at_least_200_trials(self) -> None:
        rng = random.Random(99)
        trials = 220
        verdicts = ["APPROVE", "APPROVE_WITH_NITS", "REQUEST_CHANGES"]
        severities = ["P0", "P1", "P2", "P3"]
        for trial in range(trials):
            reviews = []
            n = rng.randint(2, 4)
            for i in range(n):
                findings = []
                for j in range(rng.randint(0, 3)):
                    findings.append(
                        {
                            "severity": rng.choice(severities),
                            "title": rng.choice(["Leak", "Race", "Nit rename", "Typo"]),
                            "path": rng.choice(["a.py", "b.py"]),
                        }
                    )
                reviews.append(
                    {
                        "reviewer": f"r{i}",
                        "verdict": rng.choice(verdicts),
                        "findings": findings,
                    }
                )
            report = audit_consensus(reviews)
            has_block = any(
                f["severity"] in ("P0", "P1") for rev in reviews for f in rev["findings"]
            )
            has_changes = any(rev["verdict"] == "REQUEST_CHANGES" for rev in reviews)
            if has_block or has_changes:
                self.assertEqual(report["gate"], "hold", msg=f"trial {trial} should hold")
                self.assertFalse(report["passed"])
            else:
                self.assertEqual(report["gate"], "pass", msg=f"trial {trial} should pass: {report}")
                self.assertTrue(report["passed"])

            # Dedup never increases finding count above raw total, and reviewer
            # names on a finding are unique.
            raw_count = sum(len(r["findings"]) for r in reviews)
            self.assertLessEqual(len(report["findings"]), raw_count)
            for finding in report["findings"]:
                self.assertEqual(len(finding["reviewers"]), len(set(finding["reviewers"])))

            shuffled = list(reviews)
            rng.shuffle(shuffled)
            again = audit_consensus(shuffled)
            self.assertEqual(again["gate"], report["gate"])
            self.assertEqual(len(again["findings"]), len(report["findings"]))

        self.assertGreaterEqual(trials, 200)


if __name__ == "__main__":
    unittest.main()
