import logging
from typing import Optional

from pydantic import SecretStr

from backend.blocks._base import (
    DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks._platform_credentials import is_platform_credential
from backend.blocks.replicate._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    ReplicateCredentialsInput,
)
from backend.blocks.replicate._helper import (
    FinishedPrediction,
    ReplicateFileInputError,
    ReplicateModelNotRunnableError,
    extract_result,
    files_go_as_list,
    model_makes_files,
    run_prediction,
    runnable_version,
    save_output_files,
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
                "``audio``, ``video``, ``mask``). The files go as a list if "
                "the model's schema makes this field an array, and as one "
                "value if not."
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
        result: str = SchemaField(
            description=(
                "The output from the Replicate model. A file comes as a link "
                "that soon stops working; use `files` for the copy that lasts"
            )
        )
        files: list[MediaFileType] = SchemaField(
            description=(
                "The files the model made (images, videos, audio), saved to "
                "your Files so they last. A file that couldn't be saved is "
                "left out; `result` still has its link. Not given for a model "
                "that only answers with text"
            )
        )
        status: str = SchemaField(description="Status of the prediction")
        model_name: str = SchemaField(description="Name of the model used")

    def __init__(self):
        super().__init__(
            id="c40d75a2-d0ea-44c9-a4f6-634bb3bdab1a",
            capability_kind="primitive",
            description=(
                "Run Replicate models synchronously. Files a model makes are "
                "saved to your Files and given in `files`, which lasts; a file "
                "link in `result` soon stops working."
            ),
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
                "run_model": lambda model_ref, model_inputs, api_key, platform_key: (
                    "Mock response from Replicate model"
                )
            },
            effect=BlockEffect.WORKSPACE,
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
                and to save the files the model makes

        Yields:
            BlockOutput containing the model results and metadata
        """
        try:
            if input_data.version:
                model_ref = f"{input_data.model_name}:{input_data.version}"
            else:
                model_ref = input_data.model_name
            logger.debug(f"Running Replicate model: {model_ref}")
            model_inputs = await self._build_model_inputs(
                input_data, execution_context, credentials.api_key
            )
            output = await self.run_model(
                model_ref,
                model_inputs,
                credentials.api_key,
                is_platform_credential(credentials.id),
            )
            files = await save_output_files(
                output,
                execution_context,
                makes_files=lambda: model_makes_files(
                    credentials.api_key, input_data.model_name, input_data.version
                ),
            )
            yield "result", extract_result(output)
            if files:
                yield "files", files
            yield "status", "succeeded"
            yield "model_name", input_data.model_name
        except (ReplicateModelNotRunnableError, ReplicateFileInputError) as e:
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
        self,
        input_data: Input,
        execution_context: ExecutionContext,
        api_key: SecretStr,
    ) -> dict:
        """Merge uploaded ``files`` into ``model_inputs`` under ``file_input_field``.

        Files are converted to data URIs so Replicate can fetch them, letting
        Otto pass file references instead of inlining base64 by hand. They go
        as a list if the model's input schema makes the field an array, and
        as one value if not.
        """
        model_inputs: dict[str, str | int | float | bool | list[str]] = dict(
            input_data.model_inputs
        )
        if not input_data.files:
            return model_inputs

        # Asked first, so files the model can't take are never loaded.
        as_list = await files_go_as_list(
            api_key,
            input_data.model_name,
            input_data.version,
            input_data.file_input_field,
            len(input_data.files),
        )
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
            data_uris if as_list else data_uris[0]
        )
        return model_inputs

    async def run_model(
        self,
        model_ref: str,
        model_inputs: dict,
        api_key: SecretStr,
        platform_key: bool,
    ):
        """
        Run the Replicate model. This method can be mocked for testing.

        Waits for the prediction to finish so we can read its metrics and
        emit the run's price as ``provider_cost`` for the COST_USD resolver.
        A failed or canceled prediction raises before anything is billed.

        Args:
            model_ref: The model reference (e.g., "owner/model-name:version")
            model_inputs: The inputs to pass to the model
            api_key: The Replicate API key as SecretStr
            platform_key: Whether the key is the platform's, which is charged for

        Returns:
            The model's output as Replicate sent it
        """
        model_name, _, version = model_ref.partition(":")
        price = OFFICIAL_MODEL_PRICES.get(model_name)
        # Only a run on the platform's key is charged, so only it needs a price.
        refusal = platform_key and (
            OFFICIAL_PRICES.unpriced.get(model_name)
            or (run_refusal(price, model_inputs) if price else None)
        )
        if refusal:
            raise ReplicateModelNotRunnableError(
                f"The Replicate block can't run '{model_name}': {refusal}."
            )
        run_version = await runnable_version(
            api_key,
            model_name,
            version or None,
            allow_official=price is not None or not platform_key,
        )
        prediction = await run_prediction(
            api_key, model_name, model_inputs, version=run_version
        )

        cost_usd = _run_cost_usd(price, model_inputs, prediction)
        if cost_usd > 0:
            self.merge_stats(
                NodeExecutionStats(
                    provider_cost=cost_usd, provider_cost_type="cost_usd"
                )
            )

        if prediction.output is None:
            raise RuntimeError("Replicate prediction returned no output")
        return prediction.output


def _run_cost_usd(
    price: OfficialModelPrice | None,
    model_inputs: dict,
    prediction: FinishedPrediction,
) -> float:
    metrics = prediction.metrics
    if price is not None:
        return official_run_cost_usd(price, model_inputs, metrics, prediction.output)
    return float(metrics.get("predict_time") or 0) * _REPLICATE_USD_PER_SEC
