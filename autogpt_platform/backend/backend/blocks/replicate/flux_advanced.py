import os
from enum import Enum

from pydantic import SecretStr

from backend.blocks._base import (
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
    extract_result,
    run_prediction,
    save_output_files,
)
from backend.data.block import BlockInput
from backend.data.execution import ExecutionContext
from backend.data.model import APIKeyCredentials, CredentialsField, SchemaField
from backend.util.type import MediaFileType


# Model name enum
class ReplicateFluxModelName(str, Enum):
    @classmethod
    def _missing_(cls, value: object) -> "ReplicateFluxModelName | None":
        """A node saved on a model this list no longer offers runs on its
        replacement (``RETIRED_FLUX_MODELS``)."""
        return _replacement_for(value)

    FLUX_SCHNELL = ("Flux Schnell",)
    FLUX_PRO1_1 = ("Flux Pro 1.1",)

    @property
    def api_name(self):
        api_names = {
            ReplicateFluxModelName.FLUX_SCHNELL: "black-forest-labs/flux-schnell",
            ReplicateFluxModelName.FLUX_PRO1_1: "black-forest-labs/flux-1.1-pro",
        }
        return api_names[self]


# Models this block offered that Replicate has deprecated, and what a node
# saved on one runs on: the replacement Replicate names.
RETIRED_FLUX_MODELS: dict[str, ReplicateFluxModelName] = {
    "Flux Pro": ReplicateFluxModelName.FLUX_PRO1_1,
}


def _replacement_for(value: object) -> ReplicateFluxModelName | None:
    """The current model a saved retired value runs as; None for any other."""
    return RETIRED_FLUX_MODELS.get(value) if isinstance(value, str) else None


# Image type Enum
class ImageType(str, Enum):
    WEBP = "webp"
    JPG = "jpg"
    PNG = "png"


class ReplicateFluxAdvancedModelBlock(Block):
    class Input(BlockSchemaInput):
        credentials: ReplicateCredentialsInput = CredentialsField(
            description="The Replicate integration can be used with "
            "any API key with sufficient permissions for the blocks it is used on.",
        )
        prompt: str = SchemaField(
            description="Text prompt for image generation",
            placeholder="e.g., 'A futuristic cityscape at sunset'",
            title="Prompt",
        )
        replicate_model_name: ReplicateFluxModelName = SchemaField(
            description="The name of the Image Generation Model, i.e Flux Schnell",
            default=ReplicateFluxModelName.FLUX_SCHNELL,
            title="Image Generation Model",
            advanced=False,
        )
        seed: int | None = SchemaField(
            description="Random seed. Set for reproducible generation",
            default=None,
            title="Seed",
        )
        steps: int = SchemaField(
            description="Number of diffusion steps",
            default=25,
            title="Steps",
        )
        guidance: float = SchemaField(
            description=(
                "Controls the balance between adherence to the text prompt and image quality/diversity. "
                "Higher values make the output more closely match the prompt but may reduce overall image quality."
            ),
            default=3,
            title="Guidance",
        )
        interval: float = SchemaField(
            description=(
                "Interval is a setting that increases the variance in possible outputs. "
                "Setting this value low will ensure strong prompt following with more consistent outputs."
            ),
            default=2,
            title="Interval",
        )
        aspect_ratio: str = SchemaField(
            description="Aspect ratio for the generated image",
            default="1:1",
            title="Aspect Ratio",
            placeholder="Choose from: 1:1, 16:9, 2:3, 3:2, 4:5, 5:4, 9:16",
        )
        output_format: ImageType = SchemaField(
            description="File format of the output image",
            default=ImageType.WEBP,
            title="Output Format",
        )
        output_quality: int = SchemaField(
            description=(
                "Quality when saving the output images, from 0 to 100. "
                "Not relevant for .png outputs"
            ),
            default=80,
            title="Output Quality",
        )
        safety_tolerance: int = SchemaField(
            description="Safety tolerance, 1 is most strict and 5 is most permissive",
            default=2,
            title="Safety Tolerance",
        )

        @classmethod
        def validate_data(
            cls,
            data: BlockInput,
            exclude_fields: set[str] | None = None,
        ) -> str | None:
            """Check a node saved on a retired model as its replacement: the
            JSON schema lists only the current models, so it would refuse the
            saved value before the ``replicate_model_name`` field resolves it.
            Works on a copy, so the caller's data keeps the saved value."""
            replacement = _replacement_for(data.get("replicate_model_name"))
            if replacement is not None:
                data = {**data, "replicate_model_name": replacement.value}
            return super().validate_data(data, exclude_fields=exclude_fields)

    class Output(BlockSchemaOutput):
        result: str = SchemaField(
            description=(
                "Link to the image on Replicate. It stops working after an "
                "hour; use `files` for the copy that lasts"
            )
        )
        files: list[MediaFileType] = SchemaField(
            description=(
                "The image, saved to your Files so it lasts. Not given if it "
                "couldn't be saved; `result` still has the link"
            )
        )

    def __init__(self):
        super().__init__(
            id="90f8c45e-e983-4644-aa0b-b4ebe2f531bc",
            description=(
                "This block runs Flux models on Replicate with advanced settings. "
                "`files` is the copy saved to your Files, which lasts; the "
                "`result` link stops working after an hour."
            ),
            categories={BlockCategory.AI, BlockCategory.MULTIMEDIA},
            input_schema=ReplicateFluxAdvancedModelBlock.Input,
            output_schema=ReplicateFluxAdvancedModelBlock.Output,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "replicate_model_name": ReplicateFluxModelName.FLUX_SCHNELL,
                "prompt": "A beautiful landscape painting of a serene lake at sunrise",
                "seed": None,
                "steps": 25,
                "guidance": 3.0,
                "interval": 2.0,
                "aspect_ratio": "1:1",
                "output_format": ImageType.PNG,
                "output_quality": 80,
                "safety_tolerance": 2,
            },
            test_output=[
                (
                    "result",
                    "https://replicate.com/output/generated-image-url.jpg",
                ),
            ],
            test_mock={
                "run_model": lambda api_key, model_name, prompt, seed, steps, guidance, interval, aspect_ratio, output_format, output_quality, safety_tolerance: (
                    "https://replicate.com/output/generated-image-url.jpg"
                ),
            },
            test_credentials=TEST_CREDENTIALS,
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
        # If the seed is not provided, generate a random seed
        seed = input_data.seed
        if seed is None:
            seed = int.from_bytes(os.urandom(4), "big")

        # Run the model using the provided inputs
        result = await self.run_model(
            api_key=credentials.api_key,
            model_name=input_data.replicate_model_name.api_name,
            prompt=input_data.prompt,
            seed=seed,
            steps=input_data.steps,
            guidance=input_data.guidance,
            interval=input_data.interval,
            aspect_ratio=input_data.aspect_ratio,
            output_format=input_data.output_format,
            output_quality=input_data.output_quality,
            safety_tolerance=input_data.safety_tolerance,
        )
        files = await save_output_files(result, execution_context)
        yield "result", result
        if files:
            yield "files", files

    async def run_model(
        self,
        api_key: SecretStr,
        model_name,
        prompt,
        seed,
        steps,
        guidance,
        interval,
        aspect_ratio,
        output_format,
        output_quality,
        safety_tolerance,
    ):
        prediction = await run_prediction(
            api_key,
            model_name,
            {
                "prompt": prompt,
                "seed": seed,
                "steps": steps,
                "guidance": guidance,
                "interval": interval,
                "aspect_ratio": aspect_ratio,
                "output_format": output_format,
                "output_quality": output_quality,
                "safety_tolerance": safety_tolerance,
            },
        )
        output = prediction.output
        # Flux Schnell answers a list of image URLs; give the first.
        if isinstance(output, list) and output:
            output = output[0]
        return extract_result(output)
