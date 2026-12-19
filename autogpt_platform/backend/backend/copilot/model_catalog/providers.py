import asyncio
import re
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from aiohttp import ClientError
from pydantic import BaseModel, SecretStr

from backend.util.cache import cached
from backend.util.product_analytics import safe_error_detail
from backend.util.request import HTTPClientError, HTTPServerError, Requests
from backend.util.settings import Settings

from .costs import fal_price, published_tiers, replicate_price
from .schema import ModelSpec, Schema, fal_spec, replicate_spec

Provider = Literal["fal", "replicate"]
FAL = "https://api.fal.ai/v1/models"
QUEUE = "https://queue.fal.run"
REPLICATE = "https://api.replicate.com/v1"
PRICING_ERRORS = (
    ClientError,
    HTTPClientError,
    HTTPServerError,
    TimeoutError,
    ValueError,
    ArithmeticError,
    TypeError,
    KeyError,
)


class Prediction(BaseModel):
    request_id: str
    status: Literal["pending", "failed", "succeeded", "canceled", "aborted"]
    output: object = None
    started: bool = False
    failure_reason: str | None = None


class Catalog:
    def __init__(self, provider: Provider, api_key: SecretStr):
        self.provider: Provider = provider
        self.key = api_key

    async def request(
        self,
        method: str,
        url: str,
        *,
        params: dict | None = None,
        payload: Schema | None = None,
    ) -> Schema:
        prefix = "Key" if self.provider == "fal" else "Bearer"
        headers = {"Authorization": f"{prefix} {self.key.get_secret_value()}"}
        response = await Requests(retry_max_attempts=1).request(
            method,
            url,
            headers=headers,
            params=params,
            json=payload,
            timeout=30,
            allow_redirects=False,
        )
        if not response.ok:
            raise ValueError(
                f"Unexpected model provider response (HTTP {response.status})."
            )
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Incomplete provider response.")
        return data

    async def search(self, query: str) -> list[Schema]:
        if not query.strip():
            raise ValueError("Provide a search query, for example 'speech to text'.")
        if self.provider == "fal":
            data = await self.request(
                "GET", FAL, params={"q": query, "limit": 8, "status": "active"}
            )
            return [
                {
                    "model": m["endpoint_id"],
                    "category": (m.get("metadata") or {}).get("category"),
                    "description": ((m.get("metadata") or {}).get("description") or "")[
                        :240
                    ],
                }
                for m in data["models"][:8]
            ]
        data = await self.request(
            "GET", REPLICATE + "/search", params={"query": query, "limit": 8}
        )
        models = data["models"]
        return [
            {
                "model": f"{m['owner']}/{m['name']}",
                "description": (m.get("description") or "")[:240],
            }
            for entry in models[:8]
            if (m := entry.get("model", entry)).get("owner")
            and m.get("name")
            and m.get("visibility", "public") == "public"
        ]

    async def describe(self, model: str) -> ModelSpec:
        parts = model.split("/")
        if (
            len(parts) < 2
            or (self.provider == "replicate" and len(parts) != 2)
            or not all(
                re.fullmatch(r"[A-Za-z0-9][\w.\-]*", part, re.ASCII) for part in parts
            )
        ):
            raise ValueError("Use the exact provider model ID returned by search.")
        if self.provider == "fal":
            data = await self.request(
                "GET", FAL, params={"endpoint_id": model, "expand": "openapi-3.0"}
            )
            for item in data["models"]:
                if (
                    item["endpoint_id"] == model
                    and item.get("openapi")
                    and (item.get("metadata") or {}).get("status") == "active"
                ):
                    return fal_spec(model, item["openapi"])
            raise ValueError(
                "Fal did not return an active endpoint with an input schema."
            )
        data = await self.request("GET", f"{REPLICATE}/models/{model}")
        return replicate_spec(model, data)

    async def price(self, spec: ModelSpec, inputs: Schema) -> Decimal:
        if self.provider == "fal":
            response = await self.request(
                "POST",
                FAL + "/pricing/estimate",
                params={"expand": "account_pricing"},
                payload={"items": [{"endpoint_id": spec.model, "input": inputs}]},
            )
            return fal_price(response, spec.model)
        return await asyncio.to_thread(
            replicate_price, await _pricing_page(spec.model), spec, inputs
        )

    async def submit(
        self, spec: ModelSpec, inputs: Schema, *, webhook: str | None = None
    ) -> str:
        if self.provider == "fal":
            response = await self.request(
                "POST",
                f"{QUEUE}/{spec.model}",
                payload=inputs,
                params={"fal_webhook": webhook} if webhook else None,
            )
            request_id = response["request_id"]
        else:
            if not spec.version:
                raise ValueError("Replicate did not publish a model version.")
            payload: Schema = {"version": spec.version, "input": inputs}
            if webhook:
                payload.update(webhook=webhook, webhook_events_filter=["completed"])
            response = await self.request(
                "POST", REPLICATE + "/predictions", payload=payload
            )
            request_id = response["id"]
        if not isinstance(request_id, str) or not re.fullmatch(
            r"[a-zA-Z0-9_-]+", request_id
        ):
            raise ValueError("Unexpected provider request identifier.")
        return request_id

    def _failure_reason(self, error: object) -> str | None:
        if isinstance(error, dict):
            error = error.get("message")
        if not isinstance(error, str):
            return None
        return safe_error_detail(error, redact=(self.key.get_secret_value(),)) or None

    async def poll(self, model: str, request_id: str) -> Prediction:
        result = Prediction(request_id=request_id, status="pending")
        if self.provider == "replicate":
            data = await self.request("GET", f"{REPLICATE}/predictions/{request_id}")
            if data["status"] in ("failed", "canceled", "aborted"):
                result.status = data["status"]
                if result.status == "failed":
                    result.failure_reason = self._failure_reason(data.get("error"))
                result.started = isinstance(data.get("started_at"), str) and bool(
                    data["started_at"]
                )
            elif data["status"] == "succeeded":
                result.status = "succeeded"
                if "output" in data:
                    result.output = data["output"]
            return result
        app = "/".join(model.split("/")[:2])
        url = f"{QUEUE}/{app}/requests/{request_id}"
        state = await self.request("GET", url + "/status")
        if state["status"] == "FAILED" or (
            state["status"] == "COMPLETED" and state.get("error")
        ):
            result.status = "failed"
            result.failure_reason = self._failure_reason(state.get("error"))
        elif state["status"] == "COMPLETED":
            result.status = "succeeded"
        return result

    async def output(
        self, model: str, request_id: str, prediction: Prediction | None
    ) -> object:
        if self.provider == "fal":
            app = "/".join(model.split("/")[:2])
            return await self.request("GET", f"{QUEUE}/{app}/requests/{request_id}")
        prediction = prediction or await self.poll(model, request_id)
        if (
            prediction.status != "succeeded"
            or "output" not in prediction.model_fields_set
        ):
            raise ValueError("Prediction output unavailable.")
        return prediction.output

    async def billed(
        self, model: str, request_id: str, submitted_at: float
    ) -> Decimal | None:
        billing_key = Settings().secrets.fal_billing_api_key
        billing = Catalog("fal", SecretStr(billing_key)) if billing_key else self
        # Fal defaults to the last 24h. Include the original request even
        # after an outage, allowing five minutes for clock skew.
        start = datetime.fromtimestamp(submitted_at - 300, UTC).isoformat(
            timespec="seconds"
        )
        data = await billing.request(
            "GET",
            FAL + "/billing-events",
            params={"request_id": request_id, "start": start},
        )
        events = data.get("billing_events")
        if (
            not isinstance(events, list)
            or data.get("has_more") is not False
            or any(
                not isinstance(event, dict)
                or event.get("request_id") != request_id
                or event.get("endpoint_id") != model
                for event in events
            )
        ):
            raise ValueError("Incomplete Fal billing response.")
        if not events:
            return None
        charges = [Decimal(str(e["cost_total"])) for e in events]
        if any(not charge.is_finite() or charge < 0 for charge in charges):
            raise ValueError("Invalid Fal billing amount.")
        return sum(charges, Decimal(0))


async def _pricing_page(model: str) -> str:
    page = await Requests(retry_max_attempts=1).get(
        f"https://replicate.com/{model}", timeout=15, allow_redirects=False
    )
    if not page.ok:
        raise ValueError(f"Unexpected pricing response (HTTP {page.status}).")
    return page.text()


@cached(ttl_seconds=60, maxsize=128)
async def replicate_pricing_hint(model: str, version: str) -> str:
    """Only cache the public hint. Reprice the exact inputs before each debit."""
    tiers = await asyncio.to_thread(published_tiers, await _pricing_page(model), model)
    if not tiers or all(
        any(line.get("metric") == "gpu_seconds" for line in tier.get("prices", []))
        for tier in tiers
    ):
        return "This model needs a personal Replicate key because its cost cannot be quoted in advance."
    return "Use prepare to check whether these settings can be paid for with platform credits."
