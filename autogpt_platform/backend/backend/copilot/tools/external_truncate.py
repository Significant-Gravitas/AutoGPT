"""JSON-preserving truncation for oversized external MCP tool responses.

External MCP clients receive typed JSON responses validated against each tool's
``outputSchema``. When a reply exceeds ``MAX_TOOL_OUTPUT_SIZE``, slicing the
JSON string mid-token would break JSON validity and omit ``structuredContent``.
This module shortens oversized JSON objects while keeping them valid JSON, or
returns ``None`` so the caller can return a bounded ``ErrorResponse``.
"""

from __future__ import annotations

import heapq
import json
from typing import Any

from backend.util.truncate import truncate

_MIN_STR_LIMIT = 64
_STEP2_STR_LIMIT = 512
_FREEFORM_DICT_MIN_KEYS = 25
_MAX_STR_SEARCH_STEPS = 12
_MAX_TRIM_STEPS = 64
_PROTECTED_STRING_KEYS = frozenset(
    {"id", "url", "path", "share_url", "webhook_url", "content_base64", "enum"}
)
_PROTECTED_KEY_SUFFIXES = ("_id", "_url", "_link")


def fit_external_json(raw_output: str, max_chars: int) -> str | None:
    """Shorten an oversized external JSON object to fit within ``max_chars``.

    * Preserves machine-readable strings (root ``type``, ``enum`` options, IDs,
      URLs, links, paths, and ``content_base64``) verbatim.
    * Shrinks unprotected freeform strings first when that alone fits.
    * Otherwise computes subtree sizes once and greedily trims the container
      (list with ``len > 1`` or nested freeform dict with ``len > 25``) holding
      the largest direct byte weight, bounded by ``_MAX_TRIM_STEPS``.
    * Never empties a list to zero items and never mutates fixed sub-model
      dictionaries; returns ``None`` when the payload cannot be fitted safely.
    """
    try:
        data = json.loads(raw_output)
        if not isinstance(data, dict):
            return None
        return _fit_dict(data, max_chars)
    except (ValueError, TypeError, RecursionError):
        return None


def _is_protected_string_key(key: str, *, is_root: bool) -> bool:
    return (
        (is_root and key == "type")
        or key in _PROTECTED_STRING_KEYS
        or key.endswith(_PROTECTED_KEY_SUFFIXES)
    )


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _has_long_unprotected_string(
    node: Any,
    limit: int,
    *,
    is_root: bool = False,
    protected: bool = False,
) -> bool:
    if isinstance(node, str):
        return not protected and len(node) > limit
    if isinstance(node, list):
        return any(
            _has_long_unprotected_string(item, limit, protected=protected)
            for item in node
        )
    if isinstance(node, dict):
        return any(
            _has_long_unprotected_string(
                v,
                limit,
                protected=protected or _is_protected_string_key(k, is_root=is_root),
            )
            for k, v in node.items()
        )
    return False


def _shrink_strings(
    node: Any,
    str_limit: int,
    *,
    is_root: bool = False,
    protected: bool = False,
) -> Any:
    if isinstance(node, str):
        if protected or len(node) <= str_limit:
            return node
        return truncate(node, str_limit)
    if isinstance(node, list):
        return [_shrink_strings(item, str_limit, protected=protected) for item in node]
    if isinstance(node, dict):
        return {
            k: _shrink_strings(
                v,
                str_limit,
                protected=protected or _is_protected_string_key(k, is_root=is_root),
            )
            for k, v in node.items()
        }
    return node


def _fit_strings_only(data: dict[str, Any], max_chars: int) -> str | None:
    if not _has_long_unprotected_string(data, _MIN_STR_LIMIT, is_root=True):
        return None
    smallest = _dump(_shrink_strings(data, _MIN_STR_LIMIT, is_root=True))
    if len(smallest) > max_chars:
        return None
    lo, hi = _MIN_STR_LIMIT, max_chars
    best = smallest
    for _ in range(_MAX_STR_SEARCH_STEPS):
        if lo >= hi:
            break
        mid = (lo + hi + 1) // 2
        candidate = _dump(_shrink_strings(data, mid, is_root=True))
        if len(candidate) <= max_chars:
            best = candidate
            lo = mid
        else:
            hi = mid - 1
    return best


def _mark_dead(node: Any, dead: set[int]) -> int:
    """Record container IDs inside a removed subtree and return its approx size."""
    if isinstance(node, str):
        return len(node) + 2
    if isinstance(node, list):
        dead.add(id(node))
        return 2 + sum(_mark_dead(item, dead) + 1 for item in node)
    if isinstance(node, dict):
        dead.add(id(node))
        return 2 + sum(len(k) + _mark_dead(v, dead) + 4 for k, v in node.items())
    return 8


def _collect_trimmable(
    node: Any,
    depth: int,
    heap: list[tuple[int, int, int, list[Any] | dict[str, Any]]],
    counter: list[int],
) -> tuple[int, int]:
    """Single bottom-up pass returning ``(total_size, trimmable_subtree_size)``.

    Each trimmable container (a list with ``len > 1`` or a nested dict at
    ``depth >= 1`` with ``len > _FREEFORM_DICT_MIN_KEYS``) is scored by its
    *direct* size (total size minus already-counted trimmable descendants) so
    an oversized nested dict inside a small list is trimmed before its parent.
    """
    if isinstance(node, str):
        return len(node) + 2, 0
    if isinstance(node, list):
        total = 2
        trimmable_children = 0
        for item in node:
            sz, trim_sz = _collect_trimmable(item, depth + 1, heap, counter)
            total += sz + 1
            trimmable_children += trim_sz
        if len(node) > 1:
            direct = max(1, total - trimmable_children)
            counter[0] += 1
            heapq.heappush(heap, (-direct, -depth, counter[0], node))
            return total, total
        return total, trimmable_children
    if isinstance(node, dict):
        total = 2
        trimmable_children = 0
        for k, v in node.items():
            sz, trim_sz = _collect_trimmable(v, depth + 1, heap, counter)
            total += len(k) + sz + 4
            trimmable_children += trim_sz
        if depth >= 1 and len(node) > _FREEFORM_DICT_MIN_KEYS:
            direct = max(1, total - trimmable_children)
            counter[0] += 1
            heapq.heappush(heap, (-direct, -depth, counter[0], node))
            return total, total
        return total, trimmable_children
    return 8, 0


def _trim_containers(
    working: dict[str, Any],
    max_chars: int,
) -> bool:
    """Greedily trim containers in-place in bounded O(N) time without dumping."""
    heap: list[tuple[int, int, int, list[Any] | dict[str, Any]]] = []
    counter = [0]
    approx_total, _ = _collect_trimmable(working, 0, heap, counter)
    dead: set[int] = set()
    trimmed = False
    steps = 0

    def run_budget(target: int) -> None:
        nonlocal approx_total, trimmed, steps
        while approx_total > target and heap and steps < _MAX_TRIM_STEPS:
            neg_direct, neg_depth, _, culprit = heapq.heappop(heap)
            if id(culprit) in dead:
                continue
            if isinstance(culprit, list):
                if len(culprit) <= 1:
                    continue
                new_len = max(1, len(culprit) // 2)
                removed = culprit[new_len:]
                del culprit[new_len:]
                saved = sum(_mark_dead(item, dead) + 1 for item in removed)
                approx_total -= saved
                trimmed = True
                steps += 1
                if len(culprit) > 1:
                    remaining = max(1, -neg_direct - saved)
                    counter[0] += 1
                    heapq.heappush(heap, (-remaining, neg_depth, counter[0], culprit))
            else:
                if len(culprit) == 0:
                    continue
                new_len = len(culprit) // 2
                keys_to_drop = list(culprit)[new_len:]
                saved = 0
                for key in keys_to_drop:
                    saved += len(key) + _mark_dead(culprit.pop(key), dead) + 4
                approx_total -= saved
                trimmed = True
                steps += 1
                if len(culprit) > 0:
                    remaining = max(1, -neg_direct - saved)
                    counter[0] += 1
                    heapq.heappush(heap, (-remaining, neg_depth, counter[0], culprit))

    # Leave small headroom for JSON escaping and the omitted-items note.
    run_budget(max(0, max_chars - 64))
    if trimmed and len(_dump(working)) > max_chars and heap and steps < _MAX_TRIM_STEPS:
        approx_total = len(_dump(working))
        run_budget(max(0, max_chars - 64))
    return trimmed


def _fit_dict(data: dict[str, Any], max_chars: int) -> str | None:
    if len(_dump(data)) <= max_chars:
        return _dump(data)

    if (fitted := _fit_strings_only(data, max_chars)) is not None:
        return fitted

    working: dict[str, Any] = (
        _shrink_strings(data, _STEP2_STR_LIMIT, is_root=True)
        if _has_long_unprotected_string(data, _STEP2_STR_LIMIT, is_root=True)
        else data
    )
    trimmed = _trim_containers(working, max_chars)
    if trimmed and isinstance(working.get("message"), str):
        working["message"] = f"{working['message']} … (omitted items)"

    fitted = _dump(working)
    if len(fitted) <= max_chars:
        return fitted
    if _has_long_unprotected_string(working, _MIN_STR_LIMIT, is_root=True):
        shrunk = _dump(_shrink_strings(working, _MIN_STR_LIMIT, is_root=True))
        if len(shrunk) <= max_chars:
            return shrunk
    return None
