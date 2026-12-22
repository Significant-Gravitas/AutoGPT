"""Only quote prices we can bound from the submitted request."""

import json
import logging
import re
from decimal import Decimal
from typing import Any

from prometheus_client import Counter

from .media import WorkspaceMedia
from .schema import ModelSpec, Schema

logger = logging.getLogger(__name__)
replicate_pricing_parse_failures = Counter(
    "model_catalog_replicate_pricing_parse_failures_total",
    "Replicate model pages without a readable pricing configuration",
)

UNPRICED = (
    "No reliable price for these settings. Choose another model or use a personal key."
)
CREDITS_PER_USD = 150
COUNT_FIELDS = (
    "num_outputs",
    "num_images",
    "number_of_images",
    "num_videos",
    "num_samples",
    "batch_size",
)


def credits(usd: Decimal) -> int:
    if not usd.is_finite() or usd < 0:
        raise ValueError(UNPRICED)
    if not usd:
        return 0
    # Bound exponents before expanding an untrusted Decimal to integers.
    if usd.adjusted() < -3:
        return 1
    if usd.adjusted() > 12:
        raise ValueError(UNPRICED)
    numerator, denominator = usd.as_integer_ratio()
    return (numerator * CREDITS_PER_USD + denominator - 1) // denominator


def fal_price(response: Schema, model: str) -> Decimal:
    items = response.get("items") or []
    if (
        response.get("currency") != "USD"
        or response.get("pricing") != "account"
        or response.get("status") != "complete"
        or response.get("confidence") != "exact"
        or len(items) != 1
        or items[0].get("endpoint_id") != model
        or items[0].get("status") != "complete"
        or items[0].get("error")
        or items[0].get("warnings")
        or response.get("cost_total") is None
    ):
        raise ValueError(UNPRICED)
    return Decimal(str(response["cost_total"]))


def replicate_price(page: str, spec: ModelSpec, inputs: Schema) -> Decimal:
    # Replicate's prediction API omits prices. Read the same public billing
    # configuration as the model page, and refuse ambiguous quantities/tiers.
    tiers = published_tiers(page, spec.model)
    fields = spec.input_fields(spec.resolve(spec.inputs))
    values = {**{k: v.get("default") for k, v in fields.items()}, **inputs}
    matching = [tier for tier in tiers if _matches(tier.get("criteria", []), values)]
    if len(matching) != 1 or not matching[0].get("prices"):
        raise ValueError(UNPRICED)
    prices = matching[0]["prices"]
    if any(
        line["metric"].endswith("_output_duration_seconds") for line in prices
    ) and _has_media_input(values, {"properties": fields}):
        # Editing and dubbing can ignore duration and follow the source length.
        raise ValueError(UNPRICED)
    if any(
        line["metric"].endswith("_output_count")
        or line["metric"].endswith("_output_duration_seconds")
        for line in prices
    ):
        output = spec.resolve(spec.outputs)
        kind = output.get("type")
        if isinstance(kind, list):
            kinds = [value for value in kind if value != "null"]
            kind = kinds[0] if len(kinds) == 1 else None
        if kind == "array" and not any(k in values for k in COUNT_FIELDS):
            raise ValueError(UNPRICED)
        if kind not in ("string", "array"):
            raise ValueError(UNPRICED)
    return sum((_line(item, values) for item in prices), Decimal(0))


def _has_media_input(value: Any, schema: Schema) -> bool:
    """Decline duration pricing when a source could dictate output length."""
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        return any(_has_media_input(v, properties.get(k, {})) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_media_input(item, schema.get("items", {})) for item in value)
    if not isinstance(value, str) or not value.strip():
        return False
    if isinstance(value, WorkspaceMedia):
        # The stored filename determines the MIME label. Check the encoded
        # signature too, without decoding another copy of a large file.
        return not value.startswith(
            ("data:image/png;base64,iVBORw0KGgo", "data:image/jpeg;base64,/9j/")
        )
    ref = value.strip().lower()
    return (
        "://" in ref
        or ref.startswith(("//", "/", "./", "../", "file:", "data:"))
        or schema.get("format") in ("uri", "url", "binary", "data-uri")
        or bool(re.fullmatch(r"\S+\.[a-z][a-z0-9]{1,9}(?:[?#].*)?", ref))
    )


def published_tiers(page: str, model: str) -> list[Schema]:
    for script in re.findall(
        r'<script[^>]*type="application/json"[^>]*>(.*?)</script>', page, re.DOTALL
    ):
        if '"billingConfig"' not in script:
            continue
        try:
            props = json.loads(script)
        except json.JSONDecodeError:
            continue
        if isinstance(props, dict) and props.get("modelName") == model:
            config = props.get("billingConfig")
            if isinstance(config, dict) and isinstance(
                config.get("current_tiers"), list
            ):
                return config["current_tiers"]
    replicate_pricing_parse_failures.inc()
    logger.error("Could not parse Replicate billing configuration for %s", model)
    raise ValueError(UNPRICED)


def _matches(criteria: list[Schema], values: Schema) -> bool:
    for criterion in criteria:
        if criterion.get("type") != "equals":
            raise ValueError(UNPRICED)
        if criterion["title"] == "model variant":
            # Veo exposes the audio switch as a boolean but prices it by name.
            audio = values.get("generate_audio")
            variant = criterion["value"]
            if (
                not isinstance(audio, bool)
                or variant not in ("with_audio", "without_audio")
                or "model_variant" in values
                or "variant" in values
            ):
                raise ValueError(UNPRICED)
            if audio != (variant == "with_audio"):
                return False
            continue
        field = {
            "target resolution": "resolution",
            "with audio": "generate_audio",
            "second of output video": "duration",
        }.get(criterion["title"])
        if not field or values.get(field) is None:
            raise ValueError(UNPRICED)
        if str(criterion["value"]).lower() != str(values[field]).lower():
            return False
    return True


_UNITS = {
    "run_count": ("run", "prediction"),
    "image_output_count": ("output image", "image"),
    "video_output_count": ("output video", "video"),
    "audio_output_count": ("audio output", "output audio file"),
    "video_output_duration_seconds": ("second of output video",),
    "audio_output_duration_seconds": ("second of output audio",),
    "character_input_count": ("character", "input character"),
}


def _line(item: Schema, values: Schema) -> Decimal:
    match = re.fullmatch(r"\$([0-9]+(?:\.[0-9]+)?)", item["price"].replace(",", ""))
    if not match or item.get("type") != "per-unit":
        raise ValueError(UNPRICED)
    metric = item["metric"]
    for unit in _UNITS.get(metric, ()):
        if item["title"] == f"per {unit}":
            return Decimal(match[1]) * _units(metric, values)
        plural = (
            unit.replace("second of", "seconds of")
            if "second of" in unit
            else unit + "s"
        )
        for scale, divisor in (("thousand", 1000), ("million", 1000000)):
            if item["title"] == f"per {scale} {plural}":
                return Decimal(match[1]) * _units(metric, values) / divisor
    raise ValueError(UNPRICED)


def _units(metric: str, values: dict[str, Any]) -> int:
    if metric == "run_count":
        return 1
    if metric in {"image_output_count", "video_output_count", "audio_output_count"}:
        keys = [k for k in COUNT_FIELDS if k in values]
        if not keys:
            return 1
        if len(keys) == 1 and type(values[keys[0]]) is int and values[keys[0]] > 0:
            return values[keys[0]]
    if metric in {"video_output_duration_seconds", "audio_output_duration_seconds"}:
        duration = str(
            values.get("duration", values.get("duration_seconds", ""))
        ).removesuffix("s")
        if re.fullmatch(r"[1-9]\d{0,4}", duration):
            return int(duration) * _units("video_output_count", values)
    if metric == "character_input_count" and isinstance(values.get("text"), str):
        return len(values["text"])
    raise ValueError(UNPRICED)
