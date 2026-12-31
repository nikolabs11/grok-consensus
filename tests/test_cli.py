"""Subprocess CLI tests for demo and score."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) if not existing else str(SRC) + os.pathsep + existing
    # CLI tests must stay offline.
    for key in (
        "XAI_API_KEY",
        "GROK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ):
        env.pop(key, None)
    return env


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "grok_consensus.cli", *args],
        cwd=str(ROOT),
        env=_env(),
        text=True,
        capture_output=True,
        check=False,
    )


class CliDemoTests(unittest.TestCase):
    def test_demo_human_exit_zero(self) -> None:
        proc = _run(["demo"])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        self.assertIn("JSON consensus", proc.stdout)
        self.assertIn("Vision point consensus", proc.stdout)
        self.assertIn("Audit consensus", proc.stdout)
        self.assertNotIn("Traceback", proc.stderr)

    def test_demo_json_exit_zero(self) -> None:
        proc = _run(["demo", "--json"])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["mode"], "demo")
        self.assertTrue(payload["json"]["quorum_passed"])
        self.assertTrue(payload["vision"]["passed"])
        self.assertTrue(payload["audit"]["passed"])
        self.assertTrue(payload["offline"])


class CliScoreTests(unittest.TestCase):
    def test_score_json_pass_exit_zero(self) -> None:
        payload = {
            "responses": [
                {"model": "grok-4", "json": {"ok": True, "n": 2}},
                {"model": "peer", "json": {"ok": True, "n": 2}},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.json"
            out = Path(tmp) / "out.json"
            src.write_text(json.dumps(payload), encoding="utf-8")
            proc = _run(["score", "--mode", "json", "--input", str(src), "--out", str(out), "--json"])
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            report = json.loads(proc.stdout)
            self.assertTrue(report["quorum_passed"])
            written = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(written["quorum_passed"])

    def test_score_json_hold_exit_two(self) -> None:
        payload = {
            "responses": [
                {"model": "grok-4", "json": {"flag": True}},
                {"model": "peer", "json": {"flag": 1}},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.json"
            src.write_text(json.dumps(payload), encoding="utf-8")
            proc = _run(["score", "--mode", "json", "--input", str(src), "--json"])
            self.assertEqual(proc.returncode, 2, msg=proc.stderr + proc.stdout)
            report = json.loads(proc.stdout)
            self.assertFalse(report["quorum_passed"])

    def test_score_vision_pass_and_hold(self) -> None:
        good = {
            "model_points": {
                "grok-4": [{"label": "ball", "x": 10, "y": 10}],
                "peer": [{"label": "ball", "x": 11, "y": 10}],
            }
        }
        bad = {
            "model_points": {
                "grok-4": [{"label": "ball", "x": 10, "y": 10}],
                "peer": [{"label": "ball", "x": 80, "y": 10}],
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            good_path = Path(tmp) / "good.json"
            bad_path = Path(tmp) / "bad.json"
            good_path.write_text(json.dumps(good), encoding="utf-8")
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            ok = _run(["score", "--mode", "vision", "--input", str(good_path), "--json"])
            hold = _run(["score", "--mode", "vision", "--input", str(bad_path), "--json"])
            self.assertEqual(ok.returncode, 0, msg=ok.stderr + ok.stdout)
            self.assertEqual(hold.returncode, 2, msg=hold.stderr + hold.stdout)
            self.assertTrue(json.loads(ok.stdout)["passed"])
            self.assertFalse(json.loads(hold.stdout)["passed"])

    def test_score_audit_pass_and_hold(self) -> None:
        good = {
            "reviews": [
                {"reviewer": "grok-4", "verdict": "APPROVE", "findings": []},
                {"reviewer": "peer", "verdict": "APPROVE_WITH_NITS", "findings": []},
            ]
        }
        bad = {
            "reviews": [
                {
                    "reviewer": "grok-4",
                    "verdict": "REQUEST_CHANGES",
                    "findings": [{"severity": "P0", "title": "Blocker", "path": "x.py"}],
                },
                {"reviewer": "peer", "verdict": "APPROVE", "findings": []},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            good_path = Path(tmp) / "good.json"
            bad_path = Path(tmp) / "bad.json"
            good_path.write_text(json.dumps(good), encoding="utf-8")
            bad_path.write_text(json.dumps(bad), encoding="utf-8")
            ok = _run(["score", "--mode", "audit", "--input", str(good_path), "--json"])
            hold = _run(["score", "--mode", "audit", "--input", str(bad_path), "--json"])
            self.assertEqual(ok.returncode, 0, msg=ok.stderr + ok.stdout)
            self.assertEqual(hold.returncode, 2, msg=hold.stderr + hold.stdout)
            self.assertEqual(json.loads(ok.stdout)["gate"], "pass")
            self.assertEqual(json.loads(hold.stdout)["gate"], "hold")

    def test_score_human_output(self) -> None:
        payload = {
            "responses": [
                {"model": "a", "json": {"n": 1}},
                {"model": "b", "json": {"n": 1}},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.json"
            src.write_text(json.dumps(payload), encoding="utf-8")
            proc = _run(["score", "--mode", "json", "--input", str(src)])
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertIn("json consensus", proc.stdout)
            self.assertIn("quorum_passed: True", proc.stdout)


if __name__ == "__main__":
    unittest.main()
