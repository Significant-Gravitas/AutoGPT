import functools
import hashlib
import io
import os
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PIL import Image
from pydantic import SecretStr, ValidationError

from forge.components.image_gen import ImageGeneratorComponent
from forge.components.image_gen.image_gen import ImageGeneratorConfiguration
from forge.file_storage.base import FileStorage
from forge.llm.providers.openai import OpenAICredentials

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")


@pytest.fixture
def image_gen_component(storage: FileStorage):
    try:
        cred = OpenAICredentials.from_env()
    except ValidationError:
        cred = OpenAICredentials(api_key=SecretStr("test"))

    return ImageGeneratorComponent(storage, openai_credentials=cred)


@pytest.fixture
def huggingface_image_gen_component(storage: FileStorage):
    config = ImageGeneratorConfiguration(
        image_provider="huggingface",
        huggingface_api_token=SecretStr("1"),
        huggingface_image_model="CompVis/stable-diffusion-v1-4",
    )
    return ImageGeneratorComponent(storage, config=config)


@pytest.fixture(params=[256, 512, 1024])
def image_size(request):
    """Parametrize image size."""
    return request.param


@pytest.mark.skipif(not OPENAI_API_KEY, reason="OPENAI_API_KEY not set")
def test_dalle(image_gen_component: ImageGeneratorComponent):
    """Test image generation via OpenAI's images API.

    The component only asks OpenAI for 1024x1024, so this is the only size
    exercised here.
    """
    generate_and_validate(
        image_gen_component,
        image_provider="dalle",
        image_size=1024,
    )


@pytest.mark.xfail(reason="HuggingFace image generation is unreliable in CI.")
@pytest.mark.parametrize(
    "image_model",
    ["CompVis/stable-diffusion-v1-4", "stabilityai/stable-diffusion-2-1"],
)
def test_huggingface(
    image_gen_component: ImageGeneratorComponent,
    image_size,
    image_model,
):
    """Test HuggingFace image generation."""
    generate_and_validate(
        image_gen_component,
        image_provider="huggingface",
        image_size=image_size,
        hugging_face_image_model=image_model,
    )


@pytest.mark.xfail(reason="SD WebUI call does not work.")
def test_sd_webui(image_gen_component: ImageGeneratorComponent, image_size):
    """Test SD WebUI image generation."""
    generate_and_validate(
        image_gen_component,
        image_provider="sd_webui",
        image_size=image_size,
    )


@pytest.mark.xfail(reason="SD WebUI call does not work.")
def test_sd_webui_negative_prompt(
    image_gen_component: ImageGeneratorComponent, image_size
):
    gen_image = functools.partial(
        image_gen_component.generate_image_with_sd_webui,
        prompt="astronaut riding a horse",
        size=image_size,
        extra={"seed": 123},
    )

    # Generate an image with a negative prompt
    image_path = lst(
        gen_image(negative_prompt="horse", output_file=Path("negative.jpg"))
    )
    with Image.open(image_path) as img:
        neg_image_hash = hashlib.md5(img.tobytes()).hexdigest()

    # Generate an image without a negative prompt
    image_path = lst(gen_image(output_file=Path("positive.jpg")))
    with Image.open(image_path) as img:
        image_hash = hashlib.md5(img.tobytes()).hexdigest()

    assert image_hash != neg_image_hash


def lst(txt):
    """Extract the file path from the output of `generate_image()`"""
    return Path(txt.split(": ", maxsplit=1)[1].strip())


def generate_and_validate(
    image_gen_component: ImageGeneratorComponent,
    image_size,
    image_provider,
    hugging_face_image_model=None,
    **kwargs,
):
    """Generate an image and validate the output."""
    image_gen_component.config.image_provider = image_provider
    if hugging_face_image_model:
        image_gen_component.config.huggingface_image_model = hugging_face_image_model
    prompt = "astronaut riding a horse"

    image_path = lst(image_gen_component.generate_image(prompt, image_size, **kwargs))
    assert image_path.exists()
    with Image.open(image_path) as img:
        assert img.size == (image_size, image_size)


@pytest.mark.parametrize(
    "return_text",
    [
        # Delay
        '{"error":"Model [model] is currently loading","estimated_time": [delay]}',
        '{"error":"Model [model] is currently loading"}',  # No delay
        '{"error:}',  # Bad JSON
        "",  # Bad Image
    ],
)
@pytest.mark.parametrize(
    "image_model",
    ["CompVis/stable-diffusion-v1-4", "stabilityai/stable-diffusion-2-1"],
)
@pytest.mark.parametrize("delay", [10, 0])
def test_huggingface_fail_request_with_delay(
    huggingface_image_gen_component: ImageGeneratorComponent,
    image_size,
    image_model,
    return_text,
    delay,
):
    return_text = return_text.replace("[model]", image_model).replace(
        "[delay]", str(delay)
    )

    with patch("requests.post") as mock_post:
        if return_text == "":
            # Test bad image
            mock_post.return_value.status_code = 200
            mock_post.return_value.ok = True
            mock_post.return_value.content = b"bad image"
        else:
            # Test delay and bad json
            mock_post.return_value.status_code = 500
            mock_post.return_value.ok = False
            mock_post.return_value.text = return_text

        huggingface_image_gen_component.config.huggingface_image_model = image_model
        prompt = "astronaut riding a horse"

        with patch("time.sleep") as mock_sleep:
            # Verify request fails.
            result = huggingface_image_gen_component.generate_image(prompt, image_size)
            assert result == "Error creating image."

            # Verify retry was called with delay if delay is in return_text
            if "estimated_time" in return_text:
                mock_sleep.assert_called_with(delay)
            else:
                mock_sleep.assert_not_called()


@pytest.mark.parametrize(
    "config, has_openai_key, method",
    [
        ({}, False, None),
        ({}, True, "generate_image_with_dalle"),
        ({"huggingface_api_token": "1"}, False, "generate_image_with_hf"),
        ({"huggingface_api_token": "1"}, True, "generate_image_with_dalle"),
        ({"sd_webui_auth": "a:b"}, False, "generate_image_with_sd_webui"),
        (
            {"sd_webui_auth": "a:b", "huggingface_api_token": "1"},
            False,
            "generate_image_with_sd_webui",
        ),
        ({"image_provider": "huggingface"}, True, "generate_image_with_dalle"),
        ({"image_provider": "sdwebui"}, True, "generate_image_with_sd_webui"),
    ],
)
def test_the_provider_depends_on_the_credentials(
    config: dict[str, str],
    has_openai_key: bool,
    method: str | None,
    storage: FileStorage,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("HUGGINGFACE_API_TOKEN", raising=False)
    monkeypatch.delenv("SD_WEBUI_AUTH", raising=False)
    key = OpenAICredentials(api_key=SecretStr("1")) if has_openai_key else None
    component = ImageGeneratorComponent(
        storage, ImageGeneratorConfiguration.model_validate(config), key
    )

    assert bool(list(component.get_commands())) is (method is not None)
    if method:
        generate = Mock(return_value="Saved")
        monkeypatch.setattr(component, method, generate)
        assert component.generate_image("A horse", 1024) == "Saved"


def test_huggingface_image_is_saved(storage: FileStorage):
    component = ImageGeneratorComponent(
        storage,
        ImageGeneratorConfiguration(
            image_provider="huggingface", huggingface_api_token=SecretStr("1")
        ),
    )
    content = io.BytesIO()
    Image.new("RGB", (8, 8)).save(content, "JPEG")

    with patch("requests.post") as post:
        post.return_value.ok = True
        post.return_value.content = content.getvalue()
        image_path = lst(component.generate_image("A horse", 1024))

    with Image.open(image_path) as image:
        assert image.size == (8, 8)
    assert post.call_args.args[0] == (
        "https://router.huggingface.co/hf-inference/models/"
        "stabilityai/stable-diffusion-3-medium-diffusers"
    )


def test_huggingface_fail_request_no_delay(
    mocker, huggingface_image_gen_component: ImageGeneratorComponent
):
    # Mock requests.post
    mock_post = mocker.patch("requests.post")
    mock_post.return_value.status_code = 500
    mock_post.return_value.ok = False
    mock_post.return_value.text = (
        '{"error":"Model CompVis/stable-diffusion-v1-4 is currently loading"}'
    )

    # Mock time.sleep
    mock_sleep = mocker.patch("time.sleep")

    result = huggingface_image_gen_component.generate_image(
        "astronaut riding a horse", 512
    )

    assert result == "Error creating image."

    # Verify retry was not called.
    mock_sleep.assert_not_called()


def test_huggingface_fail_request_bad_json(
    mocker, huggingface_image_gen_component: ImageGeneratorComponent
):
    # Mock requests.post
    mock_post = mocker.patch("requests.post")
    mock_post.return_value.status_code = 500
    mock_post.return_value.ok = False
    mock_post.return_value.text = '{"error:}'

    # Mock time.sleep
    mock_sleep = mocker.patch("time.sleep")

    result = huggingface_image_gen_component.generate_image(
        "astronaut riding a horse", 512
    )

    assert result == "Error creating image."

    # Verify retry was not called.
    mock_sleep.assert_not_called()


def test_huggingface_fail_request_bad_image(
    mocker, huggingface_image_gen_component: ImageGeneratorComponent
):
    # Mock requests.post
    mock_post = mocker.patch("requests.post")
    mock_post.return_value.status_code = 200

    result = huggingface_image_gen_component.generate_image(
        "astronaut riding a horse", 512
    )

    assert result == "Error creating image."
