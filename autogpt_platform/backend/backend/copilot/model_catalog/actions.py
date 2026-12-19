"""Provider-independent request schema and actions for native model tools."""

from typing import Any, Literal

from aiohttp import ClientError
from pydantic import BaseModel, ConfigDict, Field

from backend.copilot.model_billing import refund_model_run, submit_model_run
from backend.util.request import HTTPClientError, HTTPServerError

from .jobs import Jobs
from .providers import replicate_pricing_hint
from .schema import Schema

FAL_QUOTE_NOTICE = (
    "With platform credits, getting a price sends the full inputs, including the contents of selected workspace files, "
    "to Fal even if you decide against running the model."
)


class CatalogInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["search", "describe", "prepare", "run", "status"] = Field(
        description="Step in the model request."
    )
    query: str = Field("", description="Task or model keywords for search.")
    model_id: str = Field(
        "",
        description="ID from search for describe or prepare.",
        json_schema_extra={"entity": None},
    )
    inputs: dict[str, Any] = Field(
        default_factory=dict,
        description="For prepare, match the model schema. Use workspace:// for files.",
    )
    request_id: str = Field(
        "",
        description="ID from prepare for run or status.",
        json_schema_extra={"entity": None},
    )


async def dispatch(jobs: Jobs, data: CatalogInput) -> Schema:
    if data.action == "search":
        return {"models": await jobs.catalog.search(data.query)}
    if data.action == "describe":
        spec = await jobs.catalog.describe(data.model_id)
        description = spec.describe()
        if jobs.catalog.provider == "fal" and jobs.funded:
            description["pricing_notice"] = FAL_QUOTE_NOTICE
        elif jobs.funded and spec.version:
            try:
                description["pricing_notice"] = await replicate_pricing_hint(
                    spec.model, spec.version
                )
            except (
                HTTPClientError,
                HTTPServerError,
                ClientError,
                TimeoutError,
                ValueError,
                KeyError,
                TypeError,
            ):
                description["pricing_notice"] = (
                    "Pricing is unavailable. Use prepare to check again."
                )
        return description
    if data.action == "prepare":
        return await jobs.prepare(data.model_id, data.inputs)
    if data.action == "run":
        return await submit_model_run(jobs, data.request_id)
    return await jobs.status(data.request_id, refund_model_run)
