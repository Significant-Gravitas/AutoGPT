from collections.abc import Awaitable, Callable
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from aiohttp import ClientError
from pydantic import ValidationError
from redis.asyncio.lock import Lock as AsyncRedisLock

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks._platform_credentials import is_platform_credential
from backend.blocks.fal import _auth as fal
from backend.blocks.replicate import _auth as replicate
from backend.data.execution import ExecutionContext
from backend.data.model import (
    APIKeyCredentials,
    CredentialsField,
    NodeExecutionStats,
    SchemaField,
)
from backend.util.exceptions import BlockInputError
from backend.util.request import HTTPClientError, HTTPServerError

from .jobs import Jobs
from .providers import Catalog, Provider, replicate_pricing_hint
from .reservations import Reservation
from .schema import Schema
from .settlement import Refund

FAL_QUOTE_NOTICE = (
    "Getting a price sends the full inputs, including the contents of selected workspace files, "
    "to Fal even if you decide against running the model."
)


class CatalogInput(BlockSchemaInput):
    action: Literal["search", "describe", "prepare", "run", "status"] = SchemaField(
        description="Search by task, describe one model, prepare and quote inputs, run once, then check status."
    )
    query: str = SchemaField(
        default="",
        description="Search keywords such as image editing, speech to text or music.",
    )
    model_id: str = SchemaField(
        default="",
        description="Exact model ID from search. Only for describe or prepare.",
    )
    inputs: dict[str, Any] = SchemaField(
        default={},
        description="For prepare only. Match the described schema. Use workspace:// file references for media.",
    )
    request_id: str = SchemaField(
        default="",
        description="For run or status only. Copy the request ID from prepare exactly.",
    )


class CatalogOutput(BlockSchemaOutput):
    result: dict[str, Any] = SchemaField(
        description="Search results, model schema, credit quote, or job status with text, files, structured data and credits charged."
    )


class ModelCatalogBase(Block):
    provider: Provider
    chat_only = True

    def __init__(
        self,
        block_id: str,
        provider: Provider,
        inputs: type[CatalogInput],
        test_key: APIKeyCredentials,
        test_input: Schema,
    ):
        self.provider = provider
        self.reservation: Reservation | None = None
        self.submitted = False
        super().__init__(
            id=block_id,
            description=f"Discover and run {provider.title()} models in chat for images, video, audio, speech, music, transcription, 3D and more. Search by task, describe a model, prepare validated inputs for a credit quote, run once, then use status to retrieve saved files and data.",
            categories={BlockCategory.AI, BlockCategory.SEARCH},
            input_schema=inputs,
            output_schema=CatalogOutput,
            effect=BlockEffect.WORKSPACE,
            test_credentials=test_key,
            test_input={
                "credentials": test_input,
                "action": "search",
                "query": "music",
            },
            test_output=[("result", {"models": [{"model": "example/music"}]})],
            test_mock={"search": lambda *args, **kwargs: [{"model": "example/music"}]},
        )

    async def search(self, catalog: Catalog, query: str) -> list[Schema]:
        return await catalog.search(query)

    async def prepare_chat_run(
        self,
        data: Schema,
        context: ExecutionContext,
        *,
        cost: int,
        exec_kwargs: Schema,
        locks: list[AsyncRedisLock],
        refund: Refund,
    ) -> int:
        if data.get("action") == "run":
            if data.get("inputs") or data.get("query") or data.get("model_id"):
                raise self._invalid("Run with the prepared request ID only.")
            try:
                quote, lock = await Jobs.verified_quote(
                    context,
                    exec_kwargs["credentials"].id,
                    self.provider,
                    data.get("request_id"),
                )
            except ValueError as exc:
                raise self._invalid(str(exc)) from exc
            locks.append(lock)
            if is_platform_credential(exec_kwargs["credentials"].id) != bool(quote):
                raise self._invalid("The connection does not match the quote.")
            cost = quote
        exec_kwargs.update(model_debit=cost, model_refund=refund)
        return cost

    async def finish_chat_run(
        self, refund: Callable[[Reservation, int], Awaitable[None]]
    ) -> None:
        if self.reservation is not None and not self.submitted:
            await refund(self.reservation, self.reservation.amount)
            await self.reservation.release()

    def record(self, usd: Decimal) -> None:
        self.submitted = True
        self.merge_stats(
            NodeExecutionStats(provider_cost=float(usd), provider_cost_type="cost_usd")
        )

    async def run(
        self,
        input_data: CatalogInput,
        *,
        credentials: APIKeyCredentials,
        execution_context: ExecutionContext,
        model_debit: int | None = None,
        model_refund: Refund | None = None,
        **kwargs,
    ) -> BlockOutput:
        catalog = Catalog(self.provider, credentials.api_key)
        jobs = Jobs(
            catalog,
            execution_context,
            credentials.id,
            is_platform_credential(credentials.id),
            self.reservation,
        )
        try:
            result = await self._dispatch(input_data, jobs, model_debit, model_refund)
        except (HTTPClientError, HTTPServerError) as exc:
            if input_data.action == "status":
                raise self._invalid(
                    f"{self.provider.title()} could not return the request status (HTTP {exc.status_code}). "
                    "Check the request ID and connection. Do not resubmit."
                ) from None
            raise self._invalid(
                f"{self.provider.title()} rejected {input_data.action} (HTTP {exc.status_code}). Check the model and its inputs."
            ) from None
        except (ClientError, TimeoutError):
            raise self._invalid(
                "The provider could not be reached. For a submitted request, check status using the original ID. Do not resubmit."
            ) from None
        except (ValidationError, KeyError, TypeError, InvalidOperation):
            raise self._invalid(
                "Could not verify this model's schema, price or job. Check the model and request ID."
            ) from None
        except ValueError as exc:
            raise self._invalid(str(exc)) from exc
        yield "result", result

    def _invalid(self, message: str) -> BlockInputError:
        return BlockInputError(message=message, block_name=self.name, block_id=self.id)

    async def _dispatch(
        self, data: CatalogInput, jobs: Jobs, debit: int | None, refund: Refund | None
    ) -> Schema:
        if data.action == "search":
            return {"models": await self.search(jobs.catalog, data.query)}
        if data.action == "describe":
            spec = await jobs.catalog.describe(data.model_id)
            description = spec.describe()
            if self.provider == "fal" and jobs.funded:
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
        if debit is None or refund is None or not jobs.context.session_id:
            raise ValueError("Prepare and run models from a chat.")
        if data.action == "prepare":
            return await jobs.prepare(data.model_id, data.inputs)
        if not data.request_id or data.inputs or data.model_id or data.query:
            raise ValueError(
                "Use only action and the prepared request ID. Prepare again to change inputs."
            )
        if data.action == "run":
            return await jobs.submit(data.request_id, debit, self.record)
        return await jobs.status(data.request_id, refund)


class FalModelCatalogBlock(ModelCatalogBase):
    class Input(CatalogInput):
        credentials: fal.FalCredentialsInput = fal.FalCredentialsField()

    def __init__(self):
        super().__init__(
            "79a4fbd6-ad5c-4119-8e0d-0921df2e8806",
            "fal",
            self.Input,
            fal.TEST_CREDENTIALS,
            fal.TEST_CREDENTIALS_INPUT,
        )


class ReplicateModelCatalogBlock(ModelCatalogBase):
    class Input(CatalogInput):
        credentials: replicate.ReplicateCredentialsInput = CredentialsField(
            description="Replicate API key or platform credits."
        )

    def __init__(self):
        super().__init__(
            "65b5badd-6074-4c80-97b8-990380539d37",
            "replicate",
            self.Input,
            replicate.TEST_CREDENTIALS,
            replicate.TEST_CREDENTIALS_INPUT,
        )
