"""Deterministic, fail-closed consensus engines for JSON, vision points, and audits."""

from __future__ import annotations

import math
import statistics
from decimal import Decimal
from typing import Any, Mapping, Sequence

JSONDict = dict[str, Any]

_APPROVE = "APPROVE"
_NITS = "APPROVE_WITH_NITS"
_CHANGES = "REQUEST_CHANGES"
_VERDICT_ALIASES = {
    "approve": _APPROVE,
    "approved": _APPROVE,
    "approve_with_nits": _NITS,
    "approve-with-nits": _NITS,
    "approve with nits": _NITS,
    "nits": _NITS,
    "request_changes": _CHANGES,
    "request-changes": _CHANGES,
    "request changes": _CHANGES,
    "reject": _CHANGES,
    "rejected": _CHANGES,
    "hold": _CHANGES,
}
_SEVERITY_ALIASES = {
    "p0": "P0",
    "p1": "P1",
    "p2": "P2",
    "p3": "P3",
    "blocker": "P0",
    "critical": "P0",
    "high": "P1",
    "medium": "P2",
    "low": "P3",
    "nit": "P3",
}


def json_consensus(
    responses: Sequence[Any],
    numeric_tol: float = 1e-6,
    quorum: int | float | None = None,
) -> JSONDict:
    """Field-by-field consensus across 2+ JSON model responses.

    ``True`` and ``1`` are distinct. ``NaN`` and ``Inf`` never agree.
    Numeric values agree when ``abs(a - b) <= numeric_tol``.
    """
    if numeric_tol < 0 or not math.isfinite(numeric_tol):
        raise ValueError("numeric_tol must be a finite number >= 0")
    models = _unwrap_json_responses(responses)
    if len(models) < 2:
        raise ValueError("json_consensus requires at least 2 model responses")
    needed = _quorum_needed(quorum, len(models))

    leaves_per_model: list[tuple[str, dict[str, Any]]] = []
    invalid_models: list[str] = []
    for name, payload in models:
        if not isinstance(payload, dict):
            invalid_models.append(name)
            leaves_per_model.append((name, {"$": payload}))
            continue
        leaves_per_model.append((name, _flatten_leaves(payload)))

    all_paths = sorted({path for _, leaves in leaves_per_model for path in leaves})
    agreed_fields: list[str] = []
    disputed_fields: list[JSONDict] = []
    consensus_leaves: dict[str, Any] = {}
    field_reports: list[JSONDict] = []

    for path in all_paths:
        observations: list[tuple[str, Any, bool]] = []
        for name, leaves in leaves_per_model:
            if path in leaves:
                observations.append((name, leaves[path], True))
            else:
                observations.append((name, None, False))
        report = _agree_field(path, observations, numeric_tol, needed)
        field_reports.append(report)
        if report["agreed"]:
            agreed_fields.append(path)
            consensus_leaves[path] = report["consensus_value"]
        else:
            disputed_fields.append(
                {
                    "field": path,
                    "reason": report["reason"],
                    "values": report["values"],
                    "agreeing_models": report["agreeing_models"],
                    "agreement_count": report["agreement_count"],
                }
            )

    total = len(all_paths)
    agreed_count = len(agreed_fields)
    agreement_ratio = 1.0 if total == 0 else agreed_count / total
    quorum_passed = (
        not invalid_models
        and not disputed_fields
        and all(item["agreement_count"] >= needed for item in field_reports)
        and total >= 0
    )
    if invalid_models:
        quorum_passed = False
        disputed_fields.append(
            {
                "field": "$",
                "reason": "non_object_payload",
                "values": {name: payload for name, payload in models if name in invalid_models},
                "agreeing_models": [],
                "agreement_count": 0,
            }
        )

    return {
        "mode": "json",
        "models": [name for name, _ in models],
        "consensus_value": _unflatten_leaves(consensus_leaves) if consensus_leaves else {},
        "agreed_fields": agreed_fields,
        "disputed_fields": disputed_fields,
        "agreement_ratio": agreement_ratio,
        "quorum": needed,
        "quorum_passed": bool(quorum_passed),
        "numeric_tol": numeric_tol,
        "field_reports": field_reports,
    }


def vision_point_consensus(
    model_points: Mapping[str, Sequence[Any]] | Sequence[Any],
    match_radius_px: float = 12.0,
    quorum: int | float | None = None,
) -> JSONDict:
    """Deterministic 1-to-1 Euclidean matching of labeled 2D points.

    Matching is optimal per label (Hungarian assignment), inclusive of
    ``match_radius_px``, and invariant to model and point permutation.
    """
    if match_radius_px < 0 or not math.isfinite(match_radius_px):
        raise ValueError("match_radius_px must be a finite number >= 0")
    parsed = _parse_model_points(model_points)
    if len(parsed) < 2:
        raise ValueError("vision_point_consensus requires at least 2 models")
    models = sorted(parsed)
    needed = _quorum_needed(quorum, len(models))

    labels = sorted({pt["label"] for pts in parsed.values() for pt in pts})
    clusters: list[JSONDict] = []
    unmatched: list[JSONDict] = []

    for label in labels:
        per_model = {m: [p for p in parsed[m] if p["label"] == label] for m in models}
        label_clusters, label_unmatched = _cluster_label(
            label, per_model, models, match_radius_px, needed
        )
        clusters.extend(label_clusters)
        unmatched.extend(label_unmatched)

    accepted = [c for c in clusters if c["accepted"]]

    errors: list[float] = []
    for cluster in accepted:
        cx, cy = cluster["centroid"]["x"], cluster["centroid"]["y"]
        for member in cluster["members"]:
            err = math.hypot(member["x"] - cx, member["y"] - cy)
            member["pixel_error"] = err
            errors.append(err)
    median_pixel_error = float(statistics.median(errors)) if errors else 0.0

    per_model_metrics: dict[str, JSONDict] = {}
    accepted_count = len(accepted)
    for model in models:
        predicted = len(parsed[model])
        matched = sum(
            1
            for cluster in accepted
            for member in cluster["members"]
            if member["model"] == model
        )
        fp = predicted - matched
        fn = accepted_count - matched
        precision = _safe_ratio(matched, matched + fp, empty=1.0 if accepted_count == 0 else 0.0)
        recall = _safe_ratio(matched, matched + fn, empty=1.0 if predicted == 0 else 0.0)
        if predicted == 0 and accepted_count == 0:
            precision = 1.0
            recall = 1.0
        f1 = 0.0 if (precision + recall) == 0 else 2.0 * precision * recall / (precision + recall)
        per_model_metrics[model] = {
            "predicted": predicted,
            "matched": matched,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    unmatched_sorted = sorted(
        unmatched, key=lambda p: (p["label"], p["model"], p["x"], p["y"], p.get("reason", ""))
    )
    passed = len(unmatched_sorted) == 0 and all(c["support"] >= needed for c in accepted)
    if any(len(parsed[m]) == 0 for m in models) and any(len(parsed[m]) > 0 for m in models):
        passed = False

    return {
        "mode": "vision",
        "models": models,
        "match_radius_px": match_radius_px,
        "quorum": needed,
        "matches": [
            {
                "label": c["label"],
                "centroid": c["centroid"],
                "support": c["support"],
                "members": c["members"],
                "max_pixel_error": c["max_pixel_error"],
            }
            for c in sorted(accepted, key=lambda c: (c["label"], c["centroid"]["x"], c["centroid"]["y"]))
        ],
        "median_pixel_error": median_pixel_error,
        "per_model": per_model_metrics,
        "unmatched": unmatched_sorted,
        "passed": bool(passed),
    }


def audit_consensus(
    reviews: Sequence[Any],
    fail_on_severity: Sequence[str] | str = ("P0", "P1"),
) -> JSONDict:
    """Aggregate structured review verdicts and findings into a release gate."""
    if not isinstance(reviews, Sequence) or isinstance(reviews, (str, bytes)):
        raise ValueError("reviews must be a sequence of review objects")
    if isinstance(fail_on_severity, bytes):
        raise ValueError("fail_on_severity must be a sequence of severity strings")
    if isinstance(fail_on_severity, str):
        sev_items: Sequence[str] = (fail_on_severity,)
    elif isinstance(fail_on_severity, Sequence):
        sev_items = fail_on_severity
    else:
        raise ValueError("fail_on_severity must be a sequence of severity strings")
    blockers_list: list[str] = []
    for item in sev_items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("fail_on_severity entries must be non-empty strings")
        blockers_list.append(_normalize_severity(item) or item.strip().upper())
    blockers = tuple(blockers_list)
    parsed: list[JSONDict] = []
    invalid: list[JSONDict] = []
    for index, raw in enumerate(reviews):
        item, error = _parse_review(raw, index)
        if error:
            invalid.append(error)
        parsed.append(item)

    verdicts = [item["verdict"] for item in parsed]
    unique_verdicts = sorted(set(verdicts))
    unanimous = len(parsed) >= 2 and len(unique_verdicts) == 1 and not invalid
    split = len(parsed) >= 2 and len(unique_verdicts) > 1

    findings_index: dict[tuple[str, str, str], JSONDict] = {}
    for item in parsed:
        for finding in item["findings"]:
            key = (finding["severity"], finding["title_key"], finding["path"])
            slot = findings_index.get(key)
            if slot is None:
                slot = {
                    "severity": finding["severity"],
                    "title": finding["title"],
                    "path": finding["path"],
                    "detail": finding["detail"],
                    "reviewers": [],
                    "ids": [],
                }
                findings_index[key] = slot
            if item["reviewer"] not in slot["reviewers"]:
                slot["reviewers"].append(item["reviewer"])
            if finding["id"] and finding["id"] not in slot["ids"]:
                slot["ids"].append(finding["id"])
            if finding["detail"] and not slot["detail"]:
                slot["detail"] = finding["detail"]

    deduped = []
    for key in sorted(findings_index):
        slot = findings_index[key]
        slot["reviewers"] = sorted(slot["reviewers"])
        slot["ids"] = sorted(slot["ids"])
        slot["reviewer_count"] = len(slot["reviewers"])
        slot["unanimous"] = slot["reviewer_count"] == len(parsed) and len(parsed) > 0
        deduped.append(slot)

    blocker_findings = [f for f in deduped if f["severity"] in blockers]
    blocker_agreement = []
    for finding in blocker_findings:
        blocker_agreement.append(
            {
                "severity": finding["severity"],
                "title": finding["title"],
                "path": finding["path"],
                "reviewers": finding["reviewers"],
                "reviewer_count": finding["reviewer_count"],
                "unanimous": finding["unanimous"],
                "split": finding["reviewer_count"] < len(parsed),
            }
        )

    hold_reasons: list[str] = []
    if len(parsed) < 2:
        hold_reasons.append("fewer_than_two_reviews")
    if invalid:
        hold_reasons.append("invalid_review")
    if any(v == _CHANGES for v in verdicts):
        hold_reasons.append("request_changes")
    if blocker_findings:
        hold_reasons.append("blocker_findings")
    if any(item["verdict"] not in (_APPROVE, _NITS, _CHANGES) for item in parsed):
        hold_reasons.append("unknown_verdict")

    gate = "hold" if hold_reasons else "pass"
    if gate == "pass" and split:
        # APPROVE vs APPROVE_WITH_NITS is a non-blocking split.
        if any(v == _CHANGES for v in verdicts):
            gate = "hold"

    return {
        "mode": "audit",
        "reviewers": [item["reviewer"] for item in parsed],
        "verdicts": {item["reviewer"]: item["verdict"] for item in parsed},
        "unanimous": unanimous,
        "split": split,
        "unique_verdicts": unique_verdicts,
        "findings": deduped,
        "blocker_findings": blocker_findings,
        "blocker_agreement": blocker_agreement,
        "fail_on_severity": list(blockers),
        "invalid_reviews": invalid,
        "hold_reasons": hold_reasons,
        "gate": gate,
        "passed": gate == "pass",
    }


def _unwrap_json_responses(responses: Sequence[Any]) -> list[tuple[str, Any]]:
    if not isinstance(responses, Sequence) or isinstance(responses, (str, bytes)):
        raise ValueError("responses must be a sequence")
    out: list[tuple[str, Any]] = []
    for index, item in enumerate(responses):
        default_name = f"model_{index}"
        if isinstance(item, Mapping) and _looks_wrapped(item):
            name = str(item.get("model") or item.get("provider") or default_name)
            if "json" in item:
                payload = item["json"]
            elif "payload" in item:
                payload = item["payload"]
            elif "parsed_json" in item:
                payload = item["parsed_json"]
            elif "data" in item:
                payload = item["data"]
            else:
                payload = item.get("response")
            out.append((name, payload))
        else:
            out.append((default_name, item))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        out = [(f"{name}#{i}", payload) for i, (name, payload) in enumerate(out)]
    return out


def _looks_wrapped(item: Mapping[str, Any]) -> bool:
    keys = set(item)
    wrapper_keys = {"model", "provider", "json", "payload", "parsed_json", "data", "response", "text"}
    payload_keys = {"json", "payload", "parsed_json", "data", "response"}
    return bool(keys & payload_keys) and keys <= wrapper_keys | payload_keys


def _escape_path_segment(segment: str, *, is_root: bool = False) -> str:
    escaped = segment.replace("\\", "\\\\").replace(".", "\\.")
    if is_root and escaped in ("", "$"):
        return f"\\{escaped}" if escaped else "\\_"
    return escaped


def _split_escaped_path(path: str) -> list[str]:
    if path == "$":
        return []
    parts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(path)
    while i < n:
        ch = path[i]
        if ch == "\\" and i + 1 < n:
            nxt = path[i + 1]
            if not parts and not buf and nxt == "_" and (i + 2 == n or path[i + 2] == "."):
                i += 2
                continue
            buf.append(nxt)
            i += 2
            continue
        if ch == ".":
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _flatten_leaves(value: Any, prefix: str = "") -> dict[str, Any]:
    leaves: dict[str, Any] = {}
    if isinstance(value, dict):
        if not value:
            leaves[prefix or "$"] = {}
            return leaves
        for key in value:
            seg = _escape_path_segment(str(key), is_root=not prefix)
            path = f"{prefix}.{seg}" if prefix else seg
            leaves.update(_flatten_leaves(value[key], path))
        return leaves
    leaves[prefix or "$"] = value
    return leaves


def _unflatten_leaves(leaves: Mapping[str, Any]) -> Any:
    if "$" in leaves and len(leaves) == 1:
        return leaves["$"]
    root: JSONDict = {}
    for path, value in leaves.items():
        parts = _split_escaped_path(path)
        if not parts:
            return value
        cursor: Any = root
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = value
    return root


def _type_tag(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if not _is_number(value):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _exact_number_diff(a: int | float, b: int | float) -> Decimal:
    da = Decimal(a) if isinstance(a, int) else Decimal(str(a))
    db = Decimal(b) if isinstance(b, int) else Decimal(str(b))
    return abs(da - db)


def _values_agree(a: Any, b: Any, numeric_tol: float) -> tuple[bool, str]:
    tag_a, tag_b = _type_tag(a), _type_tag(b)
    if tag_a == "bool" or tag_b == "bool":
        if tag_a == "bool" and tag_b == "bool" and bool(a) is bool(b) and a == b:
            return True, "exact"
        return False, "type_mismatch" if tag_a != tag_b else "value_mismatch"
    if _is_number(a) or _is_number(b):
        if not (_is_number(a) and _is_number(b)):
            return False, "type_mismatch"
        if not (_is_finite_number(a) and _is_finite_number(b)):
            return False, "non_finite"
        diff = _exact_number_diff(a, b)
        tol = Decimal(str(numeric_tol))
        if diff <= tol:
            kind = "exact" if diff == 0 else "numeric"
            return True, kind
        return False, "numeric_mismatch"
    if tag_a != tag_b:
        return False, "type_mismatch"
    if tag_a == "list":
        return _lists_agree(a, b, numeric_tol)
    if tag_a == "dict":
        if set(a) != set(b):
            return False, "value_mismatch"
        for key in a:
            ok, _ = _values_agree(a[key], b[key], numeric_tol)
            if not ok:
                return False, "value_mismatch"
        return True, "exact"
    if a == b:
        return True, "exact"
    return False, "value_mismatch"


def _lists_agree(a: list[Any], b: list[Any], numeric_tol: float) -> tuple[bool, str]:
    if len(a) != len(b):
        return False, "value_mismatch"
    ordered = True
    kinds: set[str] = set()
    for left, right in zip(a, b):
        ok, kind = _values_agree(left, right, numeric_tol)
        if not ok:
            ordered = False
            break
        kinds.add(kind)
    if ordered:
        if kinds <= {"exact"}:
            return True, "exact"
        if "set" in kinds:
            return True, "set"
        return True, "numeric" if "numeric" in kinds else "exact"
    matched = _unordered_match(a, b, numeric_tol)
    if matched:
        return True, "set"
    return False, "value_mismatch"


def _unordered_match(a: list[Any], b: list[Any], numeric_tol: float) -> bool:
    used = [False] * len(b)
    for left in a:
        found = False
        for j, right in enumerate(b):
            if used[j]:
                continue
            ok, _ = _values_agree(left, right, numeric_tol)
            if ok:
                used[j] = True
                found = True
                break
        if not found:
            return False
    return True


def _agree_field(
    path: str,
    observations: Sequence[tuple[str, Any, bool]],
    numeric_tol: float,
    needed: int,
) -> JSONDict:
    values = {name: (value if present else None) for name, value, present in observations}
    present = [(name, value) for name, value, is_present in observations if is_present]
    missing = [name for name, _, is_present in observations if not is_present]
    serial_values = {name: _json_safe(values[name]) for name in values}

    if any(_contains_non_finite(value) for _, value in present):
        return {
            "field": path,
            "agreed": False,
            "reason": "non_finite",
            "values": serial_values,
            "agreeing_models": [],
            "agreement_count": 0,
            "consensus_value": None,
            "kind": None,
        }

    best_group: list[tuple[str, Any]] = []
    best_kind = "exact"
    n = len(present)
    # Models are few; enumerate subsets for a true clique under non-transitive tolerance.
    if n <= 16:
        indices = range(n)
        for mask in range(1, 1 << n):
            group = [present[i] for i in indices if mask & (1 << i)]
            if len(group) < len(best_group):
                continue
            ok, kind = _clique_agree([v for _, v in group], numeric_tol)
            if not ok:
                continue
            if len(group) > len(best_group) or (
                len(group) == len(best_group) and _group_key(group) < _group_key(best_group)
            ):
                best_group = group
                best_kind = kind
    else:
        best_group, best_kind = _greedy_clique(present, numeric_tol)

    agreeing = [name for name, _ in best_group]
    count = len(best_group)
    agreed = count >= needed
    if not agreed:
        if missing and count < needed:
            reason = "missing_field" if not present else "below_quorum"
        elif _has_type_mismatch(present):
            reason = "type_mismatch"
        elif count > 0:
            reason = "below_quorum"
        else:
            reason = "no_agreement"
    else:
        reason = "agreed"

    consensus_value = _consensus_of([v for _, v in best_group], best_kind) if agreed else None
    return {
        "field": path,
        "agreed": bool(agreed),
        "reason": reason,
        "values": serial_values,
        "agreeing_models": agreeing,
        "agreement_count": count,
        "consensus_value": _json_safe(consensus_value) if agreed else None,
        "kind": best_kind if agreed else None,
    }


def _has_type_mismatch(present: Sequence[tuple[str, Any]]) -> bool:
    if len(present) < 2:
        return False
    tags = []
    for _, value in present:
        if _is_number(value):
            tags.append("number")
        else:
            tags.append(_type_tag(value))
    return len(set(tags)) > 1


def _group_key(group: Sequence[tuple[str, Any]]) -> tuple[str, ...]:
    return tuple(sorted(name for name, _ in group))


def _clique_agree(values: Sequence[Any], numeric_tol: float) -> tuple[bool, str]:
    if not values:
        return False, "no_agreement"
    kinds: set[str] = set()
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            ok, kind = _values_agree(values[i], values[j], numeric_tol)
            if not ok:
                return False, kind
            kinds.add(kind)
    if not kinds:
        return True, "exact"
    if "set" in kinds:
        return True, "set"
    if "numeric" in kinds:
        return True, "numeric"
    return True, "exact"


def _greedy_clique(
    present: Sequence[tuple[str, Any]], numeric_tol: float
) -> tuple[list[tuple[str, Any]], str]:
    best: list[tuple[str, Any]] = []
    best_kind = "exact"
    for i, seed in enumerate(present):
        group = [seed]
        kind = "exact"
        for other in present[i + 1 :]:
            trial = group + [other]
            ok, trial_kind = _clique_agree([v for _, v in trial], numeric_tol)
            if ok:
                group = trial
                kind = trial_kind
        if len(group) > len(best):
            best = group
            best_kind = kind
    return best, best_kind


def _consensus_of(values: Sequence[Any], kind: str) -> Any:
    if not values:
        return None
    first = values[0]
    if all(_is_number(v) for v in values):
        nums = [float(v) for v in values]
        mid = float(statistics.median(nums))
        if all(isinstance(v, int) and not isinstance(v, bool) for v in values) and mid.is_integer():
            if max(nums) - min(nums) == 0:
                return int(first)
        return mid if kind == "numeric" else (int(first) if isinstance(first, int) and not isinstance(first, bool) and all(float(v) == float(first) for v in values) else mid)
    if isinstance(first, list) and kind == "set":
        return _canonical_list(first)
    return first


def _canonical_list(values: list[Any]) -> list[Any]:
    try:
        return sorted(values, key=lambda v: json_sort_key(v))
    except TypeError:
        return list(values)


def json_sort_key(value: Any) -> tuple[Any, ...]:
    tag = _type_tag(value)
    if _is_number(value):
        return (0, float(value), tag)
    if tag == "bool":
        return (1, int(value), tag)
    if tag == "str":
        return (2, value, tag)
    if tag == "null":
        return (3, 0, tag)
    return (4, repr(value), tag)


def _contains_non_finite(value: Any) -> bool:
    if _is_number(value) and not _is_finite_number(value):
        return True
    if isinstance(value, list):
        return any(_contains_non_finite(v) for v in value)
    if isinstance(value, dict):
        return any(_contains_non_finite(v) for v in value.values())
    return False


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Inf" if value > 0 else "-Inf"
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return value


def _quorum_needed(quorum: int | float | None, n: int) -> int:
    if n < 1:
        raise ValueError("quorum requires at least one voter")
    if quorum is None:
        return n
    if isinstance(quorum, bool) or not isinstance(quorum, (int, float)):
        raise ValueError("quorum must be an int count or a float ratio in (0, 1]")
    if isinstance(quorum, float):
        if not math.isfinite(quorum) or quorum <= 0 or quorum > 1:
            raise ValueError("float quorum must be in (0, 1]")
        return max(1, math.ceil(quorum * n - 1e-12))
    if quorum < 1:
        raise ValueError("int quorum must be >= 1")
    return min(int(quorum), n) if quorum <= n else int(quorum)


def _extract_entry_points(entry: Mapping[str, Any]) -> Sequence[Any]:
    containers: list[Mapping[str, Any]] = [entry]
    for wrap_key in ("json", "parsed_json", "payload", "data", "response"):
        nested = entry.get(wrap_key)
        if isinstance(nested, Mapping):
            containers.append(nested)
    for container in containers:
        for pts_key in ("points", "model_points"):
            if pts_key in container:
                pts = container[pts_key]
                if not isinstance(pts, Sequence) or isinstance(pts, (str, bytes)):
                    raise ValueError(f"vision entry '{pts_key}' must be a list of points")
                return pts
    raise ValueError("vision entry missing 'points' list")


def _parse_model_points(
    model_points: Mapping[str, Sequence[Any]] | Sequence[Any],
) -> dict[str, list[JSONDict]]:
    parsed: dict[str, list[JSONDict]] = {}
    if isinstance(model_points, Mapping):
        items = list(model_points.items())
    elif isinstance(model_points, Sequence) and not isinstance(model_points, (str, bytes)):
        items = []
        for index, entry in enumerate(model_points):
            if not isinstance(entry, Mapping):
                raise ValueError("vision responses must be objects with model and points")
            name = str(entry.get("model") or entry.get("provider") or f"model_{index}")
            pts = _extract_entry_points(entry)
            items.append((name, pts))
    else:
        raise ValueError("model_points must be a mapping or a sequence of model objects")

    for name, pts in items:
        if not isinstance(pts, Sequence) or isinstance(pts, (str, bytes)):
            raise ValueError(f"vision points for '{name}' must be a list")
        key = str(name)
        if key in parsed:
            key = f"{key}#{len(parsed)}"
        parsed[key] = [_parse_point(p) for p in pts]
        parsed[key].sort(key=lambda p: (p["label"], p["x"], p["y"]))
    return parsed


def _parse_point(point: Any) -> JSONDict:
    if isinstance(point, Mapping):
        label = str(point.get("label") or point.get("name") or "")
        if "x" in point and "y" in point:
            x, y = point["x"], point["y"]
        elif "xy" in point and isinstance(point["xy"], Sequence) and len(point["xy"]) >= 2:
            x, y = point["xy"][0], point["xy"][1]
        else:
            raise ValueError("point must include x and y")
    elif isinstance(point, Sequence) and not isinstance(point, (str, bytes)) and len(point) >= 3:
        label, x, y = point[0], point[1], point[2]
        label = str(label)
    else:
        raise ValueError("point must be a mapping or (label, x, y)")
    try:
        xf = float(x)
        yf = float(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("point coordinates must be numeric") from exc
    if not math.isfinite(xf) or not math.isfinite(yf):
        raise ValueError("point coordinates must be finite")
    if not label:
        raise ValueError("point label must be non-empty")
    return {"label": label, "x": xf, "y": yf}


def _cluster_label(
    label: str,
    per_model: Mapping[str, list[JSONDict]],
    models: Sequence[str],
    radius: float,
    needed: int,
) -> tuple[list[JSONDict], list[JSONDict]]:
    """Match points of one label with pairwise Hungarian assignment.

    Pairwise optimal matches become candidate edges. Clusters grow by
    complete-linkage merges that keep at most one point per model. The
    result is invariant to model and point permutation.
    """
    items: list[JSONDict] = []
    for model in models:
        for point in per_model[model]:
            items.append({"model": model, "x": point["x"], "y": point["y"]})
    items.sort(key=lambda p: (p["model"], p["x"], p["y"]))
    keyed_items: list[JSONDict] = list(items)

    parent = list(range(len(keyed_items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def cluster_members(root: int) -> list[int]:
        return [i for i in range(len(keyed_items)) if find(i) == root]

    def models_in(ids: Sequence[int]) -> set[str]:
        return {keyed_items[i]["model"] for i in ids}

    def complete_link(a_ids: Sequence[int], b_ids: Sequence[int]) -> bool:
        for i in a_ids:
            for j in b_ids:
                dist = math.hypot(
                    keyed_items[i]["x"] - keyed_items[j]["x"],
                    keyed_items[i]["y"] - keyed_items[j]["y"],
                )
                if dist > radius:
                    return False
        return True

    edges: list[tuple[float, int, int, str, str]] = []
    by_model_indices: dict[str, list[int]] = {m: [] for m in models}
    for idx, point in enumerate(keyed_items):
        by_model_indices[point["model"]].append(idx)

    for i, model_a in enumerate(models):
        for model_b in models[i + 1 :]:
            idx_a = by_model_indices[model_a]
            idx_b = by_model_indices[model_b]
            if not idx_a or not idx_b:
                continue
            cost: list[list[float]] = []
            inf = 1e12
            for ia in idx_a:
                row = []
                for jb, ib in enumerate(idx_b):
                    dist = math.hypot(
                        keyed_items[ia]["x"] - keyed_items[ib]["x"],
                        keyed_items[ia]["y"] - keyed_items[ib]["y"],
                    )
                    tie = 1e-12 * (ia * max(1, len(idx_b)) + ib)
                    row.append(dist + tie if dist <= radius else inf)
                cost.append(row)
            assignment = _hungarian(cost)
            for row_i, col_j in enumerate(assignment):
                if col_j < 0:
                    continue
                ia = idx_a[row_i]
                ib = idx_b[col_j]
                dist = math.hypot(
                    keyed_items[ia]["x"] - keyed_items[ib]["x"],
                    keyed_items[ia]["y"] - keyed_items[ib]["y"],
                )
                if dist <= radius:
                    edges.append((dist, ia, ib, model_a, model_b))

    edges.sort(key=lambda e: (e[0], e[3], e[4], e[1], e[2]))
    for _, ia, ib, _, _ in edges:
        ra, rb = find(ia), find(ib)
        if ra == rb:
            continue
        members_a = cluster_members(ra)
        members_b = cluster_members(rb)
        if models_in(members_a) & models_in(members_b):
            continue
        if not complete_link(members_a, members_b):
            continue
        parent[rb] = ra

    groups: dict[int, list[int]] = {}
    for i in range(len(keyed_items)):
        groups.setdefault(find(i), []).append(i)

    finalized: list[JSONDict] = []
    unmatched: list[JSONDict] = []
    for ids in groups.values():
        members = [
            {"model": keyed_items[i]["model"], "x": keyed_items[i]["x"], "y": keyed_items[i]["y"]}
            for i in ids
        ]
        members.sort(key=lambda m: (m["model"], m["x"], m["y"]))
        cx = sum(m["x"] for m in members) / len(members)
        cy = sum(m["y"] for m in members) / len(members)
        max_err = max(math.hypot(m["x"] - cx, m["y"] - cy) for m in members)
        support = len({m["model"] for m in members})
        cluster = {
            "label": label,
            "members": members,
            "centroid": {"x": cx, "y": cy},
            "support": support,
            "max_pixel_error": max_err,
            "accepted": support >= needed,
        }
        finalized.append(cluster)
        if not cluster["accepted"]:
            for member in members:
                unmatched.append(
                    {
                        "model": member["model"],
                        "label": label,
                        "x": member["x"],
                        "y": member["y"],
                        "reason": "unmatched" if support == 1 else "below_quorum",
                    }
                )
    return finalized, unmatched


def _hungarian(cost: list[list[float]]) -> list[int]:
    """Minimum-cost assignment. Returns column index for each row, or -1."""
    if not cost:
        return []
    n_rows = len(cost)
    n_cols = len(cost[0]) if cost[0] else 0
    if n_cols == 0:
        return [-1] * n_rows
    n = max(n_rows, n_cols)
    pad = 1e9
    square = [[pad] * n for _ in range(n)]
    for i in range(n_rows):
        for j in range(n_cols):
            square[i][j] = float(cost[i][j])
    col_for_row = _hungarian_square(square)
    out = []
    for i in range(n_rows):
        j = col_for_row[i]
        if j >= n_cols or square[i][j] >= pad / 2:
            out.append(-1)
        else:
            out.append(j)
    return out


def _hungarian_square(a: list[list[float]]) -> list[int]:
    """Kuhn-Munkres assignment for a square matrix. Returns col for each row."""
    n = len(a)
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * n
    for j in range(1, n + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1
    return assignment


def _safe_ratio(num: int, den: int, empty: float) -> float:
    if den == 0:
        return empty
    return num / den


def _parse_review(raw: Any, index: int) -> tuple[JSONDict, JSONDict | None]:
    default_name = f"reviewer_{index}"
    if not isinstance(raw, Mapping):
        item = {
            "reviewer": default_name,
            "verdict": _CHANGES,
            "findings": [],
        }
        return item, {"index": index, "reason": "review_not_object"}
    reviewer = str(raw.get("reviewer") or raw.get("model") or raw.get("provider") or default_name)
    verdict_raw = raw.get("verdict") or raw.get("decision") or ""
    verdict = _normalize_verdict(verdict_raw)
    error = None
    if verdict is None:
        verdict = _CHANGES
        error = {"index": index, "reviewer": reviewer, "reason": "unknown_verdict"}
    findings_raw = raw.get("findings") or raw.get("issues") or []
    findings: list[JSONDict] = []
    if not isinstance(findings_raw, Sequence) or isinstance(findings_raw, (str, bytes)):
        error = {"index": index, "reviewer": reviewer, "reason": "findings_not_list"}
        findings_raw = []
    for f_index, finding in enumerate(findings_raw):
        parsed_finding, finding_error = _parse_finding(finding, f_index)
        findings.append(parsed_finding)
        if finding_error and error is None:
            error = {"index": index, "reviewer": reviewer, "reason": finding_error}
    return {"reviewer": reviewer, "verdict": verdict, "findings": findings}, error


def _parse_finding(finding: Any, index: int) -> tuple[JSONDict, str | None]:
    if not isinstance(finding, Mapping):
        return (
            {
                "id": f"finding_{index}",
                "severity": "P0",
                "title": "invalid finding",
                "title_key": "invalid finding",
                "path": "",
                "detail": "",
            },
            "finding_not_object",
        )
    severity = _normalize_severity(finding.get("severity") or finding.get("priority") or "")
    error = None
    if severity is None:
        severity = "P0"
        error = "unknown_severity"
    title = str(finding.get("title") or finding.get("summary") or finding.get("id") or f"finding_{index}")
    title_key = " ".join(title.lower().split())
    path = str(finding.get("path") or finding.get("file") or "")
    detail = str(finding.get("detail") or finding.get("body") or finding.get("message") or "")
    fid = str(finding.get("id") or "")
    return (
        {
            "id": fid,
            "severity": severity,
            "title": title,
            "title_key": title_key,
            "path": path,
            "detail": detail,
        },
        error,
    )


def _normalize_verdict(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    upper = text.upper().replace("-", "_").replace(" ", "_")
    if upper in (_APPROVE, _NITS, _CHANGES):
        return upper
    return _VERDICT_ALIASES.get(text.lower())


def _normalize_severity(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    upper = text.upper()
    if upper in ("P0", "P1", "P2", "P3"):
        return upper
    return _SEVERITY_ALIASES.get(text.lower())
