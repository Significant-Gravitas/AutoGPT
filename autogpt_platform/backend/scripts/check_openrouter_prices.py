"""Compare the catalog's OpenRouter display prices against OpenRouter live.

``open_router`` catalog entries bill via ``COST_USD`` against the response's
``x-total-cost`` (see ``block_cost_config._open_router_llm_cost``), so their
``input_credits_per_1m`` / ``output_credits_per_1m`` are **display only** —
they feed ``_token_rate_display`` and the builder's "$X in / $Y out per 1M"
label, never a charge. OpenRouter reprices continuously, so these figures
drift by design; this script reports the drift instead of leaving the next
person to rediscover it.

Run manually::

    poetry run python scripts/check_openrouter_prices.py

Reads ``catalog.py`` with ``ast`` rather than importing the backend, so it
runs without a configured environment. A slug missing from
``/api/v1/models`` is not necessarily gone: OpenRouter keeps serving
renamed models that only the per-model ``/endpoints`` route lists, so
missing slugs are probed there before being called unavailable.

The live price a display rate should track is the model creator's own
endpoint (Moonshot for Kimi, Z.AI for GLM, Google for Gemini) when
OpenRouter lists one, otherwise the median endpoint across providers. The
``/api/v1/models`` headline is one endpoint's price, often a single
discounted or quantized provider, so it is only used offline
(``--models-json``), when no endpoint list is fetched.

Exits 1 when any model's display rate differs from the live price, or its
endpoint list could not be fetched.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

# 100 credits/$ x 1.5 margin; mirrors block_cost_config._USD_PER_1M_DIVISOR.
CREDITS_PER_USD = 150
_MODELS_URL = "https://openrouter.ai/api/v1/models"
_ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/%s/endpoints"
# Endpoint tag prefixes of a creator's own serving, where they differ from
# the slug's creator prefix (``moonshotai/kimi-k3`` -> tag ``moonshotai``).
_FIRST_PARTY_TAGS: dict[str, tuple[str, ...]] = {
    "amazon": ("amazon-bedrock",),
    "google": ("google-ai-studio", "google-vertex"),
    "mistralai": ("mistral",),
    "qwen": ("alibaba",),
    "x-ai": ("xai",),
}
# Tag segments for a non-standard service tier of an endpoint, priced
# above or below its standard rate (``google-ai-studio/flex``), or cheaper in
# exchange for the provider using the data (``mistral/contributor``).
_SERVICE_TIER_SEGMENTS = frozenset(
    {
        "batch",
        "contributor",
        "fast",
        "flex",
        "highspeed",
        "prime",
        "priority",
        "spot",
    }
)
_CATALOG_PATH = (
    Path(__file__).resolve().parents[1]
    / "backend"
    / "data"
    / "llm_registry"
    / "catalog.py"
)


def _literal(node: ast.AST | None) -> Any:
    try:
        return ast.literal_eval(node)  # type: ignore[arg-type]
    except (ValueError, TypeError, SyntaxError):
        return None


def catalog_models(path: Path) -> list[dict[str, Any]]:
    """Every ``open_router`` CatalogModel with its authored credit rates."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", "") == "CatalogModel"
        ):
            continue
        kw = {k.arg: k.value for k in node.keywords}
        if _literal(kw.get("provider")) != "open_router":
            continue
        entry: dict[str, Any] = {
            "slug": _literal(kw.get("slug")),
            "line": node.lineno,
            "input_credits_per_1m": None,
            "output_credits_per_1m": None,
        }
        cost = kw.get("cost")
        if isinstance(cost, ast.Call):
            ckw = {k.arg: k.value for k in cost.keywords}
            for field in ("input_credits_per_1m", "output_credits_per_1m"):
                entry[field] = _literal(ckw.get(field))
        out.append(entry)
    return out


def _price(endpoint: dict[str, Any]) -> tuple[float, float]:
    pricing = endpoint.get("pricing") or {}
    return float(pricing.get("prompt") or 0), float(pricing.get("completion") or 0)


def reference_endpoint(
    slug: str, endpoints: list[dict[str, Any]]
) -> tuple[str, dict[str, Any]] | None:
    """The endpoint whose price a display rate should track, and why.

    Returns ``("first-party", endpoint)`` when the model's creator serves
    it on OpenRouter, else ``("median of N", endpoint)``: the middle
    endpoint by price (the lower one of an even count). Endpoints on a
    priced service tier (flex, priority, fast...) and ones OpenRouter
    marks as down (negative ``status``) are left out while others remain.
    """
    usable = [e for e in endpoints if (e.get("status") or 0) >= 0] or endpoints
    standard = [
        e
        for e in usable
        if not _SERVICE_TIER_SEGMENTS & set((e.get("tag") or "").split("/")[1:])
    ] or usable
    if not standard:
        return None
    creator = slug.split("/", 1)[0]
    own_tags = (creator, *_FIRST_PARTY_TAGS.get(creator, ()))
    first_party = [
        e for e in standard if (e.get("tag") or "").split("/", 1)[0] in own_tags
    ]
    pool = first_party or standard
    ranked = sorted(pool, key=_price)
    chosen = ranked[(len(ranked) - 1) // 2]
    basis = "first-party" if first_party else f"median of {len(ranked)}"
    return basis, chosen


def _fetch_endpoints(slug: str) -> tuple[str, dict[str, Any] | None]:
    """Fetch a slug's endpoint list from OpenRouter.

    Returns ``("OK", data)``, or ``("REMOVED", None)`` on 404,
    ``("NO_ENDPOINTS", data)`` when nothing serves it, or
    ``("PROBE_ERROR", None)``.
    """
    try:
        with urllib.request.urlopen(_ENDPOINTS_URL % slug, timeout=60) as resp:
            data = json.load(resp)["data"]
    except urllib.error.HTTPError as exc:
        return ("REMOVED" if exc.code == 404 else "PROBE_ERROR"), None
    except (urllib.error.URLError, KeyError, ValueError):
        return "PROBE_ERROR", None
    if not data.get("endpoints"):
        return "NO_ENDPOINTS", data
    return "OK", data


def fetch_live_models() -> list[dict[str, Any]]:
    with urllib.request.urlopen(_MODELS_URL, timeout=60) as resp:
        return json.load(resp)["data"]


def compare(
    catalog_path: Path,
    live_models: list[dict[str, Any]],
    fetch_endpoints: (
        Callable[[str], tuple[str, dict[str, Any] | None]] | None
    ) = _fetch_endpoints,
) -> list[dict[str, Any]]:
    """One row per ``open_router`` catalog model with its live reference.

    Each slug's endpoint list comes from ``fetch_endpoints`` and its price
    from :func:`reference_endpoint`. With ``fetch_endpoints=None`` (a saved
    ``/api/v1/models`` response, offline) the headline price stands in.
    """
    live = {m["id"]: m for m in live_models}

    rows: list[dict[str, Any]] = []
    for model in catalog_models(catalog_path):
        row = dict(
            model,
            status="",
            basis=None,
            alias_of=None,
            cat_input_usd=None,
            cat_output_usd=None,
            api_input_usd=None,
            api_output_usd=None,
            want_input_credits=None,
            want_output_credits=None,
        )
        if model["input_credits_per_1m"] is not None:
            row["cat_input_usd"] = model["input_credits_per_1m"] / CREDITS_PER_USD
            row["cat_output_usd"] = model["output_credits_per_1m"] / CREDITS_PER_USD

        listed = live.get(model["slug"])
        pricing: dict[str, Any] | None = None
        aliased = False
        if fetch_endpoints is None:
            if listed is not None:
                pricing = listed.get("pricing", {})
                row["basis"] = "headline"
        else:
            probe, data = fetch_endpoints(model["slug"])
            if probe == "OK" and data is not None:
                ref = reference_endpoint(model["slug"], data["endpoints"])
                if ref is not None:
                    row["basis"], endpoint = ref
                    pricing = endpoint.get("pricing", {})
                if listed is None:
                    aliased = True
                    row["alias_of"] = data.get("id")
            else:
                row["status"] = probe
        if pricing is None:
            row["status"] = row["status"] or "UNAVAILABLE"
            rows.append(row)
            continue

        row["api_input_usd"] = float(pricing.get("prompt") or 0) * 1e6
        row["api_output_usd"] = float(pricing.get("completion") or 0) * 1e6
        row["want_input_credits"] = round(row["api_input_usd"] * CREDITS_PER_USD, 4)
        row["want_output_credits"] = round(row["api_output_usd"] * CREDITS_PER_USD, 4)
        if model["input_credits_per_1m"] is None:
            row["status"] = "NO_RATES"
        elif (
            abs(row["cat_input_usd"] - row["api_input_usd"]) < 1e-9
            and abs(row["cat_output_usd"] - row["api_output_usd"]) < 1e-9
        ):
            row["status"] = "MATCH-ALIAS" if aliased else "MATCH"
        else:
            row["status"] = "DRIFT-ALIAS" if aliased else "DRIFT"
        rows.append(row)
    return rows


def _fmt(lo: float | None, hi: float | None) -> str:
    return "-" if lo is None else f"{lo:.6g} / {hi:.6g}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=_CATALOG_PATH)
    parser.add_argument(
        "--models-json",
        type=Path,
        help="use a saved /api/v1/models response and its headline prices "
        "instead of fetching",
    )
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args()

    if args.models_json is not None:
        live_models = json.loads(args.models_json.read_text(encoding="utf-8"))["data"]
        rows = compare(args.catalog, live_models, fetch_endpoints=None)
        print(
            "Offline: comparing against /api/v1/models headline prices, not the "
            "first-party or median endpoint the catalog rates track.\n",
            file=sys.stderr,
        )
    else:
        rows = compare(args.catalog, fetch_live_models())
    rows.sort(key=lambda r: (r["status"], r["slug"]))

    width = max(len(r["slug"]) for r in rows) + 1
    print(
        f"{'slug':<{width}} {'status':<13} {'basis':<14} "
        f"{'catalog $in/$out':>22} {'live $in/$out':>22}  credits in/out (want)"
    )
    print("-" * (width + 109))
    for row in rows:
        want = (
            "-"
            if row["want_input_credits"] is None
            else f"{row['want_input_credits']:g} / {row['want_output_credits']:g}"
        )
        print(
            f"{row['slug']:<{width}} {row['status']:<13} {row['basis'] or '-':<14} "
            f"{_fmt(row['cat_input_usd'], row['cat_output_usd']):>22} "
            f"{_fmt(row['api_input_usd'], row['api_output_usd']):>22}  {want}"
        )

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print(f"\ntotal open_router entries: {len(rows)}")
    for status in sorted(counts):
        print(f"  {status}: {counts[status]}")

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    drifted = [r for r in rows if r["status"].startswith("DRIFT")]
    failed = [r for r in rows if r["status"] == "PROBE_ERROR"]
    if drifted:
        print(
            f"\n{len(drifted)} model(s) drifted from OpenRouter's live price.",
            file=sys.stderr,
        )
    if failed:
        print(
            f"\n{len(failed)} model(s) could not be checked (endpoint fetch failed).",
            file=sys.stderr,
        )
    return 1 if drifted or failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
