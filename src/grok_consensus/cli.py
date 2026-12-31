"""Command-line interface for grok-consensus."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from grok_consensus import __version__
from grok_consensus.consensus import audit_consensus, json_consensus, vision_point_consensus
from grok_consensus.providers import (
    MockProvider,
    ProviderError,
    build_provider,
    extract_json_value,
)

EXIT_PASS = 0
EXIT_USAGE = 1
EXIT_HOLD = 2


def main(argv: Sequence[str] | None = None) -> None:
    raise SystemExit(run(argv))


def run(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not getattr(args, "command", None):
        parser.print_help()
        return EXIT_USAGE
    try:
        return int(args.func(args))
    except BrokenPipeError:
        return EXIT_USAGE
    except ProviderError as exc:
        _eprint(str(exc))
        return EXIT_USAGE
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        _eprint(str(exc))
        return EXIT_USAGE


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grok-consensus",
        description="Deterministic, fail-closed multi-model consensus for JSON, vision points, and audits.",
    )
    parser.add_argument("--version", action="version", version=f"grok-consensus {__version__}")
    sub = parser.add_subparsers(dest="command")

    demo = sub.add_parser("demo", help="Run an offline zero-key showcase of all three consensus modes.")
    demo.add_argument("--json", action="store_true", help="Print the demo report as JSON.")
    demo.set_defaults(func=_cmd_demo)

    score = sub.add_parser("score", help="Score saved model responses deterministically.")
    score.add_argument("--mode", required=True, choices=("json", "vision", "audit"))
    score.add_argument("--input", required=True, help="Path to a JSON file of saved responses.")
    score.add_argument("--out", help="Optional path to write the JSON report.")
    score.add_argument("--json", action="store_true", help="Print the report as JSON.")
    score.set_defaults(func=_cmd_score)

    run_p = sub.add_parser("run", help="Query providers in parallel and score JSON consensus.")
    run_p.add_argument("--prompt", required=True, help="Prompt text, or @path to read from a file.")
    run_p.add_argument(
        "--providers",
        required=True,
        help="Comma-separated provider specs, e.g. grok:grok-4,openai:gpt-4.1",
    )
    run_p.add_argument("--system", help="Optional system prompt.")
    run_p.add_argument("--timeout", type=float, default=60.0)
    run_p.add_argument("--max-retries", type=int, default=3)
    run_p.add_argument("--numeric-tol", type=float, default=1e-6)
    run_p.add_argument("--quorum", type=float, default=None)
    run_p.add_argument("--out", help="Optional path to write the JSON report.")
    run_p.add_argument("--json", action="store_true", help="Print the report as JSON.")
    run_p.set_defaults(func=_cmd_run)
    return parser


def _cmd_demo(args: argparse.Namespace) -> int:
    report = run_demo()
    _emit(report, as_json=bool(args.json), human=_format_demo(report))
    passed = (
        report["json"]["quorum_passed"]
        and report["vision"]["passed"]
        and report["audit"]["passed"]
    )
    return EXIT_PASS if passed else EXIT_HOLD


def _cmd_score(args: argparse.Namespace) -> int:
    payload = _read_json(args.input)
    report = score_payload(args.mode, payload)
    if args.out:
        _write_json(args.out, report)
    _emit(report, as_json=bool(args.json), human=_format_score(report))
    return EXIT_PASS if _report_passed(report) else EXIT_HOLD


def _cmd_run(args: argparse.Namespace) -> int:
    prompt = _read_prompt(args.prompt)
    specs = [part.strip() for part in str(args.providers).split(",") if part.strip()]
    if len(specs) < 2:
        raise ValueError("run requires at least 2 providers")
    quorum = args.quorum
    if quorum is not None and float(quorum).is_integer() and quorum >= 1 and quorum == int(quorum) and quorum > 1:
        # argparse gives float; treat values > 1 as counts.
        quorum_value: int | float | None = int(quorum)
    else:
        quorum_value = quorum

    def _call(spec: str) -> dict[str, Any]:
        provider = build_provider(
            spec,
            timeout=args.timeout,
            max_retries=args.max_retries,
        )
        result = provider.complete(prompt, system=args.system, json_mode=True)
        parsed = result.parsed_json
        if parsed is None:
            parsed = extract_json_value(result.text)
        return {
            "spec": spec,
            "model": result.model,
            "provider": result.provider,
            "json": parsed,
            "text": result.text,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "latency_ms": result.latency_ms,
            "cost_usd": result.cost_usd,
        }

    responses: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        futures = {pool.submit(_call, spec): spec for spec in specs}
        for fut in as_completed(futures):
            spec = futures[fut]
            try:
                responses.append(fut.result())
            except ProviderError as exc:  # fail closed per provider, never leak secrets
                errors.append({"spec": spec, "error": str(exc)})
            except Exception as exc:
                errors.append({"spec": spec, "error": f"{type(exc).__name__}: provider call failed"})

    responses.sort(key=lambda item: item["spec"])
    report: dict[str, Any] = {
        "mode": "run",
        "prompt": prompt,
        "providers": specs,
        "responses": [
            {
                "spec": item["spec"],
                "model": item["model"],
                "provider": item["provider"],
                "json": item["json"],
                "input_tokens": item["input_tokens"],
                "output_tokens": item["output_tokens"],
                "latency_ms": item["latency_ms"],
                "cost_usd": item["cost_usd"],
            }
            for item in responses
        ],
        "errors": errors,
    }
    if len(responses) < 2:
        report["consensus"] = None
        report["quorum_passed"] = False
        report["gate"] = "hold"
        if args.out:
            _write_json(args.out, report)
        _emit(report, as_json=True, human="")
        return EXIT_HOLD

    consensus = json_consensus(
        [{"model": item["spec"], "json": item["json"]} for item in responses],
        numeric_tol=args.numeric_tol,
        quorum=quorum_value,
    )
    report["consensus"] = consensus
    report["quorum_passed"] = bool(consensus["quorum_passed"] and not errors)
    report["gate"] = "pass" if report["quorum_passed"] else "hold"
    if args.out:
        _write_json(args.out, report)
    _emit(report, as_json=bool(args.json) or True, human="")
    return EXIT_PASS if report["quorum_passed"] else EXIT_HOLD


def run_demo() -> dict[str, Any]:
    grok = MockProvider(
        {
            "*": {
                "match_id": "demo-17",
                "home_score": 3,
                "away_score": 2,
                "verified": True,
                "confidence": 0.91,
            }
        },
        model="grok-4",
        provider="grok",
    )
    peer = MockProvider(
        {
            "*": {
                "match_id": "demo-17",
                "home_score": 3,
                "away_score": 2,
                "verified": True,
                "confidence": 0.9100004,
            }
        },
        model="peer-json",
        provider="peer",
    )
    grok_json = grok.complete("score the match", json_mode=True)
    peer_json = peer.complete("score the match", json_mode=True)
    json_report = json_consensus(
        [
            {"model": "grok-4", "json": grok_json.parsed_json},
            {"model": "peer-json", "json": peer_json.parsed_json},
        ]
    )

    vision_report = vision_point_consensus(
        {
            "grok-4": [
                {"label": "ball", "x": 120.0, "y": 80.0},
                {"label": "player_home", "x": 64.0, "y": 140.0},
            ],
            "peer-vision": [
                {"label": "ball", "x": 121.5, "y": 79.2},
                {"label": "player_home", "x": 63.4, "y": 141.1},
            ],
        },
        match_radius_px=12.0,
    )

    audit_report = audit_consensus(
        [
            {
                "reviewer": "grok-4",
                "verdict": "APPROVE_WITH_NITS",
                "findings": [
                    {
                        "id": "n1",
                        "severity": "P3",
                        "title": "Rename helper for clarity",
                        "path": "src/consensus.py",
                    }
                ],
            },
            {
                "reviewer": "peer-review",
                "verdict": "APPROVE",
                "findings": [
                    {
                        "id": "n1b",
                        "severity": "P3",
                        "title": "Rename helper for clarity",
                        "path": "src/consensus.py",
                    }
                ],
            },
        ]
    )
    return {
        "mode": "demo",
        "offline": True,
        "json": json_report,
        "vision": vision_report,
        "audit": audit_report,
    }


def _first_present(payload: dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def score_payload(mode: str, payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("score input must be a JSON object")
    if mode == "json":
        responses = _first_present(payload, ("responses", "models", "items"))
        if responses is None:
            raise ValueError("json score input requires a 'responses' array")
        return json_consensus(
            responses,
            numeric_tol=float(payload.get("numeric_tol", 1e-6)),
            quorum=payload.get("quorum"),
        )
    if mode == "vision":
        points = _first_present(payload, ("model_points", "responses", "points"))
        if points is None:
            raise ValueError("vision score input requires 'model_points'")
        return vision_point_consensus(
            points,
            match_radius_px=float(payload.get("match_radius_px", 12.0)),
            quorum=payload.get("quorum"),
        )
    if mode == "audit":
        reviews = _first_present(payload, ("reviews", "responses"))
        if reviews is None:
            raise ValueError("audit score input requires a 'reviews' array")
        fail_on = payload.get("fail_on_severity", ("P0", "P1"))
        return audit_consensus(reviews, fail_on_severity=fail_on)
    raise ValueError(f"unknown mode: {mode}")


def _report_passed(report: dict[str, Any]) -> bool:
    if "quorum_passed" in report:
        return bool(report["quorum_passed"])
    if "passed" in report:
        return bool(report["passed"])
    if report.get("gate") == "pass":
        return True
    return False


def _read_prompt(value: str) -> str:
    if value.startswith("@"):
        return Path(value[1:]).read_text(encoding="utf-8")
    return value


def _read_json(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str, payload: Any) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _emit(report: dict[str, Any], *, as_json: bool, human: str) -> None:
    if as_json or not human:
        sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
        return
    sys.stdout.write(human)
    if not human.endswith("\n"):
        sys.stdout.write("\n")


def _format_demo(report: dict[str, Any]) -> str:
    json_r = report["json"]
    vis_r = report["vision"]
    aud_r = report["audit"]
    lines = [
        "grok-consensus demo (offline, zero keys)",
        "",
        "JSON consensus",
        f"  quorum_passed: {json_r['quorum_passed']}",
        f"  agreement_ratio: {json_r['agreement_ratio']:.3f}",
        f"  agreed_fields: {', '.join(json_r['agreed_fields'])}",
        f"  consensus_value: {json.dumps(json_r['consensus_value'], sort_keys=True)}",
        "",
        "Vision point consensus",
        f"  passed: {vis_r['passed']}",
        f"  matches: {len(vis_r['matches'])}",
        f"  median_pixel_error: {vis_r['median_pixel_error']:.4f}",
        "",
        "Audit consensus",
        f"  gate: {aud_r['gate']}",
        f"  unanimous: {aud_r['unanimous']}",
        f"  split: {aud_r['split']}",
        f"  findings: {len(aud_r['findings'])}",
        "",
    ]
    return "\n".join(lines)


def _format_score(report: dict[str, Any]) -> str:
    mode = report.get("mode")
    if mode == "json":
        return (
            f"json consensus\n"
            f"  quorum_passed: {report['quorum_passed']}\n"
            f"  agreement_ratio: {report['agreement_ratio']:.3f}\n"
            f"  disputed_fields: {len(report['disputed_fields'])}\n"
        )
    if mode == "vision":
        return (
            f"vision consensus\n"
            f"  passed: {report['passed']}\n"
            f"  matches: {len(report['matches'])}\n"
            f"  median_pixel_error: {report['median_pixel_error']:.4f}\n"
            f"  unmatched: {len(report['unmatched'])}\n"
        )
    if mode == "audit":
        return (
            f"audit consensus\n"
            f"  gate: {report['gate']}\n"
            f"  unanimous: {report['unanimous']}\n"
            f"  split: {report['split']}\n"
            f"  blocker_findings: {len(report['blocker_findings'])}\n"
        )
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def _eprint(message: str) -> None:
    sys.stderr.write(message.rstrip() + "\n")


if __name__ == "__main__":
    main()
