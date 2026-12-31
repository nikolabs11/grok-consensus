"""Dedicated regression tests for all 6 Pass-1 audit findings."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from grok_consensus.cli import EXIT_HOLD, EXIT_PASS, EXIT_USAGE, run as cli_run, score_payload
from grok_consensus.consensus import audit_consensus, json_consensus, vision_point_consensus
from grok_consensus.providers import AnthropicProvider, GrokProvider, ProviderError, UrllibTransport

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestAuditRegressions(unittest.TestCase):
    def test_p1_1_line_wrapped_api_key_never_leaks_in_errors_or_cli(self) -> None:
        secret = "xai-dummy-secret-line1\nline2-must-never-leak"
        with mock.patch.dict(os.environ, {"XAI_API_KEY": secret}, clear=False):
            with self.assertRaises(ProviderError) as ctx:
                GrokProvider()
            msg = str(ctx.exception)
            self.assertNotIn("xai-dummy-secret", msg)
            self.assertNotIn("line2-must-never-leak", msg)

        # Also check transport directly with invalid header value.
        transport = UrllibTransport()
        with self.assertRaises(ProviderError) as tctx:
            transport.request(
                "POST",
                "https://api.x.ai/v1/chat/completions",
                {"Authorization": f"Bearer {secret}"},
                b"{}",
                timeout=1.0,
            )
        self.assertNotIn("xai-dummy-secret", str(tctx.exception))

        # Subprocess CLI `run` with line-wrapped key must not leak key into JSON output.
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        env["XAI_API_KEY"] = secret
        env["OPENAI_API_KEY"] = "oa-dummy-line1\r\nline2-never-leak"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "grok_consensus.cli",
                "run",
                "--prompt",
                "hi",
                "--providers",
                "grok:grok-4,openai:gpt-4.1",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        combined = proc.stdout + "\n" + proc.stderr
        self.assertEqual(proc.returncode, EXIT_HOLD)
        self.assertNotIn("xai-dummy-secret", combined)
        self.assertNotIn("line2-must-never-leak", combined)
        self.assertNotIn("oa-dummy-line1", combined)

    def test_p1_2_distinct_large_integer_ids_do_not_falsely_agree(self) -> None:
        a = 123456789012345678
        b = 123456789012345679
        self.assertEqual(float(a), float(b))  # proves IEEE-754 float collision
        report = json_consensus(
            [{"model": "grok", "json": {"id": a}}, {"model": "peer", "json": {"id": b}}],
            numeric_tol=0.0,
        )
        self.assertFalse(report["quorum_passed"])
        self.assertEqual(len(report["disputed_fields"]), 1)
        self.assertEqual(report["disputed_fields"][0]["field"], "id")

        same = json_consensus(
            [{"model": "grok", "json": {"id": a}}, {"model": "peer", "json": {"id": a}}],
            numeric_tol=0.0,
        )
        self.assertTrue(same["quorum_passed"])
        self.assertEqual(same["consensus_value"]["id"], a)

    def test_p1_3_dotted_json_keys_do_not_collide_with_nested_objects(self) -> None:
        report = json_consensus(
            [
                {"model": "grok", "json": {"account.active": True, "account": {"active": False}}},
                {"model": "peer", "json": {"account.active": False, "account": {"active": True}}},
            ]
        )
        self.assertFalse(report["quorum_passed"])
        self.assertEqual(len(report["disputed_fields"]), 2)

        agreed = json_consensus(
            [
                {"model": "grok", "json": {"account.active": True, "account": {"active": False}}},
                {"model": "peer", "json": {"account.active": True, "account": {"active": False}}},
            ]
        )
        self.assertTrue(agreed["quorum_passed"])
        self.assertEqual(
            agreed["consensus_value"],
            {"account.active": True, "account": {"active": False}},
        )

    def test_p1_4_audit_string_fail_on_severity_does_not_fail_open(self) -> None:
        reviews = [
            {
                "reviewer": "grok",
                "verdict": "APPROVE_WITH_NITS",
                "findings": [{"severity": "P1", "title": "race condition", "path": "a.py"}],
            },
            {"reviewer": "peer", "verdict": "APPROVE", "findings": []},
        ]
        report = audit_consensus(reviews, fail_on_severity="P1")
        self.assertEqual(report["fail_on_severity"], ["P1"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["gate"], "hold")
        self.assertIn("blocker_findings", report["hold_reasons"])

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "audit.json"
            src.write_text(json.dumps({"reviews": reviews, "fail_on_severity": "P1"}), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli_run(["score", "--mode", "audit", "--input", str(src), "--json"])
            self.assertEqual(rc, EXIT_HOLD)

    def test_p1_5_vision_saved_json_points_parsed_and_missing_points_fail_closed(self) -> None:
        # Saved run-like responses with nested json.points 290px apart MUST hold, not vacuously pass.
        disputed = {
            "responses": [
                {"model": "grok-4", "json": {"points": [{"label": "ball", "x": 10, "y": 10}]}},
                {"model": "peer", "json": {"points": [{"label": "ball", "x": 300, "y": 10}]}},
            ],
            "match_radius_px": 12.0,
        }
        report = score_payload("vision", disputed)
        self.assertFalse(report["passed"])
        self.assertEqual(len(report["unmatched"]), 2)

        # Matching nested json.points passes cleanly.
        matched = {
            "responses": [
                {"model": "grok-4", "json": {"points": [{"label": "ball", "x": 100, "y": 50}]}},
                {"model": "peer", "json": {"points": [{"label": "ball", "x": 103, "y": 52}]}},
            ],
            "match_radius_px": 12.0,
        }
        ok = score_payload("vision", matched)
        self.assertTrue(ok["passed"])
        self.assertEqual(len(ok["matches"]), 1)

        # Missing points key entirely MUST raise ValueError (fail closed, exit usage).
        with self.assertRaises(ValueError):
            vision_point_consensus([{"model": "grok-4", "json": {"foo": "bar"}}, {"model": "peer", "json": {"foo": "bar"}}])

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "missing_pts.json"
            bad.write_text(json.dumps({"responses": [{"model": "a", "text": "hi"}, {"model": "b", "text": "hi"}]}), encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                rc = cli_run(["score", "--mode", "vision", "--input", str(bad), "--json"])
            self.assertEqual(rc, EXIT_USAGE)

    def test_p1_6_anthropic_default_model_is_active(self) -> None:
        self.assertNotEqual(AnthropicProvider.default_model, "claude-sonnet-4-5")
        self.assertEqual(AnthropicProvider.default_model, "claude-sonnet-5-6")


if __name__ == "__main__":
    unittest.main()
