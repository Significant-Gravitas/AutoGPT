import logging
from typing import Optional

from pydantic import SecretStr
from replicate.client import Client as ReplicateClient
from replicate.prediction import Prediction

from backend.blocks._base import (
    DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks.replicate._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    ReplicateCredentialsInput,
)
from backend.blocks.replicate._helper import (
    ReplicateModelNotRunnableError,
    extract_result,
    start_prediction,
)
from backend.blocks.replicate._pricing import (
    OFFICIAL_MODEL_PRICES,
    OFFICIAL_PRICES,
    OfficialModelPrice,
    official_run_cost_usd,
    run_refusal,
)
from backend.data.execution import ExecutionContext
from backend.data.model import (
    APIKeyCredentials,
    CredentialsField,
    NodeExecutionStats,
    SchemaField,
)
from backend.util.exceptions import BlockExecutionError, BlockInputError
from backend.util.file import MediaFileType, check_total_file_size, store_media_file

logger = logging.getLogger(__name__)

# Community models are billed by run time, at a $/sec that varies by hardware
# tier (CPU $0.000100 → 8×H100 $0.005600). The API doesn't return which tier
# ran the prediction, so we pick a single rate that covers up to A100-80GB
# ($0.001875/sec) without under-billing.
# Cheaper hardware (L40S/L4/T4) is over-billed slightly; multi-GPU configs
# are still under-billed but are rare in user-facing community models.
_REPLICATE_USD_PER_SEC = 0.002000


class ReplicateModelBlock(Block):
    """
    Block for running any Replicate model with custom inputs.

    This block allows you to:
    - Use any public Replicate model
    - Pass custom inputs as a dictionary
    - Specify model versions
    - Get structured outputs with prediction metadata
    """

    direct_run_timeout_seconds = DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS

    class Input(BlockSchemaInput):
        credentials: ReplicateCredentialsInput = CredentialsField(
            description="Enter your Replicate API key to access the model API. You can obtain an API key from https://replicate.com/account/api-tokens.",
        )
        model_name: str = SchemaField(
            description="The Replicate model name (format: 'owner/model-name')",
            placeholder="stability-ai/stable-diffusion",
            advanced=False,
        )
        model_inputs: dict[str, str | int | float | bool] = SchemaField(
            default={},
            description=(
                "Dictionary of inputs to pass to the model. Values may be "
                "strings, integers, floats, or booleans — Replicate model "
                "schemas commonly require booleans (e.g. ``generate_audio``, "
                "``safety_checker``) and floats (e.g. ``temperature``, "
                "``guidance_scale``)."
            ),
            placeholder='{"prompt": "a beautiful landscape", "num_outputs": 1, "generate_audio": false}',
            advanced=False,
        )
        files: list[MediaFileType] = SchemaField(
            default_factory=list,
            description=(
                "Files (image, audio, video, etc.) to send to the model. Each "
                "file is uploaded to Replicate and passed to the model under "
                "the field named by ``file_input_field``. Pass file references "
                "(URLs, uploaded files) here instead of inlining base64 in "
                "``model_inputs``."
            ),
            advanced=False,
        )
        file_input_field: str = SchemaField(
            default="image",
            description=(
                "Name of the model input field that receives the uploaded "
                "``files``. Defaults to ``image``, the most common name. Check "
                "the model's schema on Replicate for the exact name (common "
                "alternatives: ``input_image``, ``img``, ``image_input``, "
                "``audio``, ``video``, ``mask``). A single file is sent as one "
                "value; multiple files are sent as a list."
            ),
            advanced=False,
        )
        version: Optional[str] = SchemaField(
            default=None,
            description=(
                "Version hash of the model to run. Leave empty to run the "
                "latest version: official models run through Replicate's "
                "model endpoint, and community models run their latest "
                "published version."
            ),
            placeholder="db21e45d3f7023abc2a46ee38a23973f6dce16bb082a930b0c49861f96d1e5bf",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        result: str = SchemaField(description="The output from the Replicate model")
        status: str = SchemaField(description="Status of the prediction")
        model_name: str = SchemaField(description="Name of the model used")

    def __init__(self):
        super().__init__(
            id="c40d75a2-d0ea-44c9-a4f6-634bb3bdab1a",
            capability_kind="primitive",
            description="Run Replicate models synchronously",
            categories={BlockCategory.AI},
            input_schema=ReplicateModelBlock.Input,
            output_schema=ReplicateModelBlock.Output,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "model_name": "meta/llama-2-7b-chat",
                "model_inputs": {
                    "prompt": "Hello, world!",
                    "max_new_tokens": 50,
                    "temperature": 0.7,
                    "stream": False,
                },
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("result", str),
                ("status", str),
                ("model_name", str),
            ],
            test_mock={
                "run_model": lambda model_ref, model_inputs, api_key: (
                    "Mock response from Replicate model"
                )
            },
            effect=BlockEffect.READ,
        )

    async def run(
        self,
        input_data: Input,
        *,
        credentials: APIKeyCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        """
        Execute the Replicate model with the provided inputs.

        Args:
            input_data: The input data containing model name and inputs
            credentials: The API credentials
            execution_context: Context used to resolve uploaded file references

        Yields:
            BlockOutput containing the model results and metadata
        """
        try:
            if input_data.version:
                model_ref = f"{input_data.model_name}:{input_data.version}"
            else:
                model_ref = input_data.model_name
            logger.debug(f"Running Replicate model: {model_ref}")
            model_inputs = await self._build_model_inputs(input_data, execution_context)
            result = await self.run_model(model_ref, model_inputs, credentials.api_key)
            yield "result", result
            yield "status", "succeeded"
            yield "model_name", input_data.model_name
        except ReplicateModelNotRunnableError as e:
            raise BlockInputError(
                message=str(e), block_name=self.name, block_id=self.id
            ) from e
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Error running Replicate model: {error_msg}")

            # Input validation errors (422, 400) → BlockInputError
            if (
                "422" in error_msg
                or "Input validation failed" in error_msg
                or "400" in error_msg
            ):
                raise BlockInputError(
                    message=f"Invalid model inputs: {error_msg}",
                    block_name=self.name,
                    block_id=self.id,
                ) from e
            # Everything else → BlockExecutionError
            else:
                raise BlockExecutionError(
                    message=f"Replicate model error: {error_msg}",
                    block_name=self.name,
                    block_id=self.id,
                ) from e

    async def _build_model_inputs(
        self, input_data: Input, execution_context: ExecutionContext
    ) -> dict:
        """Merge uploaded ``files`` into ``model_inputs`` under ``file_input_field``.

        Files are converted to data URIs so Replicate can fetch them, letting
        Otto pass file references instead of inlining base64 by hand. A
        single file is bound as one value; multiple files as a list — matching
        how most Replicate model schemas type their file fields.
        """
        model_inputs: dict[str, str | int | float | bool | list[str]] = dict(
            input_data.model_inputs
        )
        if not input_data.files:
            return model_inputs

        # One at a time, so the total is checked before the next is loaded.
        data_uris: list[str] = []
        total_size = 0
        for file in input_data.files:
            data_uri = await store_media_file(
                file=file,
                execution_context=execution_context,
                return_format="for_external_api",
            )
            total_size += len(data_uri)
            check_total_file_size(total_size)
            data_uris.append(str(data_uri))
        model_inputs[input_data.file_input_field] = (
            data_uris[0] if len(data_uris) == 1 else data_uris
        )
        return model_inputs

    async def run_model(self, model_ref: str, model_inputs: dict, api_key: SecretStr):
        """
        Run the Replicate model. This method can be mocked for testing.

        Uses predictions.async_create + async_wait instead of async_run so
        we can read ``prediction.metrics`` after completion and emit the
        run's price as ``provider_cost`` for the COST_USD resolver.

        Args:
            model_ref: The model reference (e.g., "owner/model-name:version")
            model_inputs: The inputs to pass to the model
            api_key: The Replicate API key as SecretStr

        Returns:
            Model output (same shape as previous async_run path)
        """
        api_key_str = api_key.get_secret_value()
        client = ReplicateClient(api_token=api_key_str)

        model_name, _, version = model_ref.partition(":")
        price = OFFICIAL_MODEL_PRICES.get(model_name)
        refusal = OFFICIAL_PRICES.unpriced.get(model_name) or (
            run_refusal(price, model_inputs) if price else None
        )
        if refusal:
            raise ReplicateModelNotRunnableError(
                f"The Replicate block can't run '{model_name}': {refusal}."
            )
        prediction = await start_prediction(
            client, model_name, version, model_inputs, priced=price is not None
        )

        await prediction.async_wait()

        # async_wait returns normally on "failed"/"canceled" — only async_run
        # raises. Without this check we'd bill partial compute time on a
        # failed run and silently yield empty output.
        if prediction.status == "failed":
            raise RuntimeError(
                f"Replicate prediction failed: {prediction.error or 'unknown error'}"
            )
        if prediction.status == "canceled":
            raise RuntimeError("Replicate prediction was canceled")

        cost_usd = _run_cost_usd(price, model_inputs, prediction)
        if cost_usd > 0:
            self.merge_stats(
                NodeExecutionStats(
                    provider_cost=cost_usd, provider_cost_type="cost_usd"
                )
            )

        if prediction.output is None:
            raise RuntimeError("Replicate prediction returned no output")
        return extract_result(prediction.output)


def _run_cost_usd(
    price: OfficialModelPrice | None, model_inputs: dict, prediction: Prediction
) -> float:
    metrics = prediction.metrics or {}
    if price is not None:
        return official_run_cost_usd(price, model_inputs, metrics, prediction.output)
    return float(metrics.get("predict_time") or 0) * _REPLICATE_USD_PER_SEC
