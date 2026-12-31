# grok-consensus

Deterministic, fail-closed multi-model consensus for JSON payloads, vision point sets, and structured code-audit verdicts.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Dependencies: none](https://img.shields.io/badge/runtime%20deps-none-brightgreen.svg)](pyproject.toml)

`grok-consensus` calls Grok and peer models through the Python standard library, then scores their answers with a quorum gate. Disagreement, type confusion, non-finite numbers, unmatched vision points, and blocker review findings all **hold**. Nothing is silently averaged into a pass.

- Repository: [https://github.com/nikolabs11/grok-consensus](https://github.com/nikolabs11/grok-consensus)
- License: MIT
- Runtime: Python `>= 3.10`, zero third-party dependencies

## Architecture

```mermaid
flowchart LR
  Prompt[Prompt or saved responses] --> Providers[Provider adapters]
  Providers --> Normalize[Normalize JSON / points / reviews]
  Normalize --> Engine{Consensus mode}
  Engine -->|json| Json[json_consensus]
  Engine -->|vision| Vision[vision_point_consensus]
  Engine -->|audit| Audit[audit_consensus]
  Json --> Gate[Fail-closed quorum gate]
  Vision --> Gate
  Audit --> Gate
  Gate -->|pass| Out0[exit 0]
  Gate -->|hold| Out2[exit 2]
```

| Mode | Function | Pass condition |
| --- | --- | --- |
| JSON | `json_consensus` | Every compared field meets quorum. `True` ≠ `1`. `NaN` / `Inf` never agree. |
| Vision | `vision_point_consensus` | Labeled 2D points match 1-to-1 within `match_radius_px`. Unmatched outliers hold. |
| Audit | `audit_consensus` | No `REQUEST_CHANGES` and no findings at `fail_on_severity` (default `P0`, `P1`). |

## 30-second quickstart

```bash
git clone https://github.com/nikolabs11/grok-consensus.git
cd grok-consensus
python3 -m pip install -e .
grok-consensus demo
```

`demo` is fully offline. It needs no API keys. It runs all three modes against fixture Grok + peer outputs and prints a short report.

JSON output:

```bash
grok-consensus demo --json
```

From a checkout without installing:

```bash
PYTHONPATH=src python3 -m grok_consensus.cli demo
```

## Install

```bash
python3 -m pip install -e .
```

Optional test extra:

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest -q
python3 -m unittest discover -s tests -v
```

## Score saved responses

`score` never calls a network API. Exit code `0` means the quorum gate passed. Exit code `2` means fail-closed hold.

```bash
grok-consensus score --mode json --input responses.json --json
grok-consensus score --mode vision --input points.json --out vision-report.json
grok-consensus score --mode audit --input reviews.json --json
```

JSON input shape:

```json
{
  "numeric_tol": 1e-6,
  "responses": [
    {"model": "grok-4", "json": {"ok": true, "score": 3}},
    {"model": "peer", "json": {"ok": true, "score": 3}}
  ]
}
```

Vision input shape:

```json
{
  "match_radius_px": 12.0,
  "model_points": {
    "grok-4": [{"label": "ball", "x": 120.0, "y": 80.0}],
    "peer": [{"label": "ball", "x": 121.5, "y": 79.2}]
  }
}
```

Audit input shape:

```json
{
  "fail_on_severity": ["P0", "P1"],
  "reviews": [
    {"reviewer": "grok-4", "verdict": "APPROVE", "findings": []},
    {"reviewer": "peer", "verdict": "APPROVE_WITH_NITS", "findings": []}
  ]
}
```

## Live run with Grok and peers

Set keys in the environment. The CLI never accepts keys as flags and never prints them.

```bash
export XAI_API_KEY=...
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
export GEMINI_API_KEY=...

grok-consensus run \
  --prompt "Return a JSON object with keys ok (boolean) and score (number)." \
  --providers grok:grok-4,openai:gpt-4.1,anthropic:claude-sonnet-5-6,gemini:gemini-2.5-pro
```

`--prompt @prompt.txt` reads the prompt from a file. Providers run in parallel. The report includes per-model token counts, latency, optional cost, and the JSON consensus gate.

Supported provider specs:

| Spec | Adapter | Default model | Key env vars |
| --- | --- | --- | --- |
| `grok:grok-4` | `GrokProvider` | `grok-4` | `XAI_API_KEY`, `GROK_API_KEY` |
| `openai:gpt-4.1` | `OpenAICompatProvider` | `gpt-4.1` | `OPENAI_API_KEY` |
| `anthropic:claude-sonnet-5-6` | `AnthropicProvider` | `claude-sonnet-5-6` | `ANTHROPIC_API_KEY` |
| `gemini:gemini-2.5-pro` | `GeminiProvider` | `gemini-2.5-pro` | `GEMINI_API_KEY`, `GOOGLE_API_KEY` |

`OpenAICompatProvider` accepts any OpenAI-compatible `base_url`.

## Python API

```python
from grok_consensus import (
    GrokProvider,
    OpenAICompatProvider,
    json_consensus,
    vision_point_consensus,
    audit_consensus,
)

grok = GrokProvider()  # reads XAI_API_KEY
peer = OpenAICompatProvider()  # reads OPENAI_API_KEY

prompt = "Return JSON with keys winner (string) and confidence (number)."
left = grok.complete(prompt, json_mode=True)
right = peer.complete(prompt, json_mode=True)

report = json_consensus(
    [
        {"model": "grok-4", "json": left.parsed_json},
        {"model": peer.model, "json": right.parsed_json},
    ],
    numeric_tol=1e-6,
)
if not report["quorum_passed"]:
    raise SystemExit("hold: models disagreed")
```

Vision verification with a base64 image:

```python
result = grok.complete(
    "Return JSON {\"points\": [{\"label\": \"ball\", \"x\": 0, \"y\": 0}]}",
    json_mode=True,
    images=[{"mime_type": "image/png", "data_b64": image_b64}],
)
```

Audit gate:

```python
gate = audit_consensus(
    [
        {"reviewer": "grok-4", "verdict": "APPROVE", "findings": []},
        {
            "reviewer": "peer",
            "verdict": "REQUEST_CHANGES",
            "findings": [{"severity": "P1", "title": "Unhandled timeout", "path": "client.py"}],
        },
    ]
)
assert gate["gate"] == "hold"
```

Inject a custom HTTP transport in tests:

```python
provider = GrokProvider(api_key="test-key", transport=fake_transport, sleeper=lambda _: None)
```

## Design principles

1. **Fail closed.** Missing keys, invalid JSON, HTTP 4xx, exhausted retries, NaN/Inf, bool/int confusion, unmatched points, split blocker reviews, and unknown verdicts all hold.
2. **Deterministic scoring.** The same saved responses always produce the same report. Vision matching is invariant to model and point order.
3. **Stdlib only.** HTTP uses `urllib.request`. Tests inject a transport and run offline.
4. **Keys stay in the environment.** Adapters load keys from env vars or an explicit constructor argument. Error messages name the variable, never the value.
5. **Retries are bounded.** HTTP 429 and 5xx retry with backoff. Other 4xx errors fail immediately.
6. **Quorum is explicit.** Default JSON and vision quorum is unanimous. Audit defaults to hold on `P0`/`P1` findings.

## Development

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m grok_consensus.cli demo
```

CI runs the suite on Python 3.10, 3.11, and 3.12.

## License

MIT © 2026 nikolabs11. See [LICENSE](LICENSE).
