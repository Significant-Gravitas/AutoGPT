"""How ReplicateModelBlock sends its ``files`` to the model.

The files are merged into ``model_inputs`` under ``file_input_field``, in the
shape the model's published input schema gives that field: a list for an
array, one value for anything else. A fake Replicate API, mounted under the
real request code with an ``httpx.MockTransport``, publishes the schemas and
records the predictions it is asked for.
"""

import json
import re
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from backend.blocks.replicate import _helper, replicate_block
from backend.blocks.replicate._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.replicate.replicate_block import ReplicateModelBlock
from backend.data.execution import ExecutionContext
from backend.executor.utils import block_usage_cost
from backend.integrations.credentials_store import replicate_credentials
from backend.util.exceptions import BlockInputError

A, B = "workspace://a", "workspace://b"
DATA = {A: "data:image/png;base64,QQ==", B: "data:image/png;base64,Qg=="}
FILE = {"type": "string", "format": "uri"}
FILES = {"type": "array", "items": FILE}
TEXT = {"type": "string"}


def _schemas(properties: dict, **named: dict) -> dict:
    """The schemas Replicate publishes for a model with these inputs."""
    return {
        "Input": {"type": "object", "title": "Input", "properties": properties},
        "Output": TEXT,
        **named,
    }


def _version(schemas: dict) -> dict:
    return {"id": "listed-1", "openapi_schema": {"components": {"schemas": schemas}}}


class FakeReplicate:
    """Publishes a model's schemas: the latest version its listing names, and
    what ``/versions/<id>`` answers, which is a pinned version or the version
    an official model serves. Answers each prediction with text at once."""

    def __init__(self):
        self.schemas: dict = _schemas({"image": FILE})
        self.version_schemas: dict | None = None
        self.official = False
        self.status = 200
        self.requests: list[str] = []
        self.predictions: list[dict] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.raw_path.decode()
        self.requests.append(f"{request.method} {path}")
        if request.method == "POST":
            self.predictions.append(json.loads(request.content)["input"])
            return httpx.Response(
                201, json={"id": "pred-1", "status": "succeeded", "output": "done"}
            )
        if "/versions/" in path:
            schemas = self.version_schemas or self.schemas
            return httpx.Response(self.status, json=_version(schemas))
        model = {"is_official": self.official, "latest_version": _version(self.schemas)}
        return httpx.Response(self.status, json=model)


@pytest.fixture(autouse=True)
def replicate(monkeypatch):
    fake = FakeReplicate()
    monkeypatch.setattr(_helper, "_transport", lambda: httpx.MockTransport(fake.answer))
    return fake


@pytest.fixture
def store(monkeypatch):
    mock = AsyncMock(side_effect=lambda file, **_: DATA[file])
    monkeypatch.setattr(replicate_block, "store_media_file", mock)
    return mock


def _make_input(**overrides):
    base = {
        "credentials": TEST_CREDENTIALS_INPUT,
        "model_name": "owner/model",
    }
    base.update(overrides)
    return ReplicateModelBlock.Input(**base)


def _exec_context():
    return ExecutionContext(user_id="user-1", graph_exec_id="exec-1")


async def _bind(input_data) -> dict:
    return await ReplicateModelBlock()._build_model_inputs(
        input_data, _exec_context(), TEST_CREDENTIALS.api_key
    )


async def _run(input_data) -> dict:
    return {
        name: value
        async for name, value in ReplicateModelBlock().run(
            input_data,
            credentials=TEST_CREDENTIALS,
            execution_context=_exec_context(),
        )
    }


def _helper_logs(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == _helper.__name__]


@pytest.mark.asyncio
async def test_one_image_reaches_an_array_input_as_a_list(replicate, store):
    """The reported bug: nano-banana-2 takes ``image_input`` as an array, and
    Replicate refused one image sent as a bare string with a 422."""
    replicate.official = True
    replicate.schemas = _schemas({"prompt": TEXT, "image_input": FILES})

    outputs = await _run(
        _make_input(
            model_name="google/nano-banana-2",
            file_input_field="image_input",
            model_inputs={"prompt": "a cat in a hat"},
            files=[A],
        )
    )

    assert replicate.predictions == [
        {"prompt": "a cat in a hat", "image_input": [DATA[A]]}
    ]
    assert replicate.requests == [
        "GET /v1/models/google/nano-banana-2",
        "GET /v1/models/google/nano-banana-2/versions/listed-1",
        "POST /v1/models/google/nano-banana-2/predictions",
    ]
    assert outputs["result"] == "done"


@pytest.mark.asyncio
async def test_a_file_sent_as_a_list_is_charged_the_models_price(replicate, store):
    """On the platform's key: one image for nano-banana-2's array input, and
    Replicate's $0.067 for the 1K image it makes."""
    replicate.official = True
    replicate.schemas = _schemas({"prompt": TEXT, "image_input": FILES})
    key = {
        name: getattr(replicate_credentials, name)
        for name in ("id", "provider", "type", "title")
    }
    block = ReplicateModelBlock()
    async for _ in block.run(
        _make_input(
            credentials=key,
            model_name="google/nano-banana-2",
            file_input_field="image_input",
            files=[A],
        ),
        credentials=replicate_credentials,
        execution_context=_exec_context(),
    ):
        pass

    assert replicate.predictions == [{"image_input": [DATA[A]]}]
    assert block.execution_stats.provider_cost == pytest.approx(0.067)
    credits, _ = block_usage_cost(
        block, {"credentials": key}, stats=block.execution_stats
    )
    assert credits == 11


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "image, files, sent",
    [
        pytest.param(FILES, [A], [DATA[A]], id="one file for files"),
        pytest.param(FILES, [A, B], [DATA[A], DATA[B]], id="files for files"),
        pytest.param(FILE, [A], DATA[A], id="one file for a file"),
        pytest.param(
            {**FILE, "nullable": True, "default": None},
            [A],
            DATA[A],
            id="one file for perhaps a file",
        ),
        pytest.param(
            {"anyOf": [FILES, {"type": "null"}]},
            [A],
            [DATA[A]],
            id="one file for perhaps files",
        ),
        pytest.param(
            {"anyOf": [FILE, {"type": "null"}]},
            [A],
            DATA[A],
            id="one file for one of a file or nothing",
        ),
        pytest.param(
            {"type": ["array", "null"], "items": FILE},
            [A],
            [DATA[A]],
            id="one file for a list of types",
        ),
        pytest.param(
            {"allOf": [{"$ref": "#/components/schemas/Images"}]},
            [A],
            [DATA[A]],
            id="one file for files by reference",
        ),
        pytest.param(
            {"$ref": "#/components/schemas/Alias"},
            [A],
            [DATA[A]],
            id="one file for files by a chain of references",
        ),
        pytest.param(
            {"allOf": [{"$ref": "#/components/schemas/Image"}]},
            [A],
            DATA[A],
            id="one file for a file by reference",
        ),
    ],
)
async def test_files_go_in_the_shape_the_schema_gives(
    replicate, store, image, files, sent
):
    replicate.schemas = _schemas(
        {"prompt": TEXT, "image": image},
        Images=FILES,
        Image=FILE,
        Alias={"oneOf": [{"$ref": "#/components/schemas/Images"}]},
    )

    result = await _bind(_make_input(model_inputs={"prompt": "hi"}, files=files))

    assert result == {"prompt": "hi", "image": sent}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pin, path",
    [
        pytest.param(
            {"version": "abc/1"},
            "/v1/models/owner/model/versions/abc%2F1",
            id="in version",
        ),
        pytest.param(
            {"model_name": "owner/model:abc"},
            "/v1/models/owner/model/versions/abc",
            id="after the model name",
        ),
    ],
)
async def test_a_pinned_version_is_read_for_its_own_schema(replicate, store, pin, path):
    replicate.schemas = _schemas({"image": FILE})
    replicate.version_schemas = _schemas({"image": FILES})

    pinned = await _bind(_make_input(files=[A], **pin))
    latest = await _bind(_make_input(files=[A]))

    assert pinned["image"] == [DATA[A]]
    assert latest["image"] == DATA[A]
    assert replicate.requests == [f"GET {path}", "GET /v1/models/owner/model"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "official", [True, None], ids=["an official model", "a listing without the flag"]
)
@pytest.mark.parametrize(
    "listed, served, sent",
    [
        pytest.param(
            {"prompt": TEXT},
            {"prompt": TEXT, "image": FILE},
            DATA[A],
            id="an input the listing lacks",
        ),
        pytest.param(
            {"image": FILE}, {"image": FILES}, [DATA[A]], id="an input typed otherwise"
        ),
    ],
)
async def test_an_official_model_is_read_for_the_version_it_serves(
    replicate, store, official, listed, served, sent
):
    """An official model's listing can name an older version than the one it
    serves: anthropic/claude-4.5-haiku's lacked the ``image`` input that
    Replicate validated runs against. A listing that doesn't say whether the
    model is official is read the same way."""
    replicate.official = official
    replicate.schemas = _schemas(listed)
    replicate.version_schemas = _schemas(served)

    result = await _bind(_make_input(files=[A]))

    assert result["image"] == sent
    assert replicate.requests == [
        "GET /v1/models/owner/model",
        "GET /v1/models/owner/model/versions/listed-1",
    ]


@pytest.mark.asyncio
async def test_several_files_for_a_one_file_input_are_refused(replicate, store):
    replicate.schemas = _schemas({"prompt": TEXT, "input_image": FILE})

    with pytest.raises(BlockInputError) as error:
        await _run(_make_input(file_input_field="input_image", files=[A, B]))

    assert str(error.value) == (
        "Replicate model 'owner/model' takes one file in 'input_image', but 2 "
        "files were given. Pass one file."
    )
    store.assert_not_awaited()
    assert replicate.predictions == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "properties, message",
    [
        pytest.param(
            {"prompt": TEXT, "image_input": FILES, "mask": FILE},
            "Replicate model 'owner/model' has no input named 'image'. Its inputs "
            "for files are: image_input, mask. Set 'file_input_field' to one of "
            "them.",
            id="a model that takes files",
        ),
        pytest.param(
            {"prompt": TEXT},
            "Replicate model 'owner/model' has no input named 'image', and its "
            "schema marks none of its inputs as a file.",
            id="a model that takes none",
        ),
    ],
)
async def test_an_input_the_model_does_not_have_is_refused(
    replicate, store, properties, message
):
    """Replicate accepts an input no schema names and the model ignores it,
    so the files would be dropped without a word."""
    replicate.schemas = _schemas(properties)

    with pytest.raises(BlockInputError, match=re.escape(message)):
        await _run(_make_input(files=[A]))

    store.assert_not_awaited()
    assert replicate.predictions == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, schemas",
    [
        pytest.param(404, {}, id="no such model"),
        pytest.param(401, {}, id="no access"),
        pytest.param(200, {}, id="no schemas"),
        pytest.param(200, {"Input": None}, id="no input schema"),
        pytest.param(200, {"Input": {"type": "object"}}, id="no inputs listed"),
    ],
)
async def test_files_go_as_before_if_the_schema_cannot_be_read(
    replicate, store, caplog, status, schemas
):
    replicate.status, replicate.schemas = status, schemas

    one = await _bind(_make_input(files=[A]))
    two = await _bind(_make_input(files=[A, B]))

    assert one["image"] == DATA[A]
    assert two["image"] == [DATA[A], DATA[B]]
    assert (
        _helper_logs(caplog)
        == ["Could not read the input schema of Replicate model owner/model"] * 2
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "schemas",
    [
        pytest.param(_schemas({"image": {"title": "Image"}}), id="an untyped input"),
        pytest.param(
            _schemas(
                {"image": {"$ref": "#/components/schemas/Loop"}},
                Loop={"allOf": [{"$ref": "#/components/schemas/Loop"}]},
            ),
            id="a reference to itself",
        ),
        pytest.param(
            {
                "Input": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": True,
                },
                "Output": TEXT,
            },
            id="an input not named, which the model allows",
        ),
    ],
)
async def test_files_go_as_before_if_the_input_has_no_type(
    replicate, store, caplog, schemas
):
    replicate.schemas = schemas

    one = await _bind(_make_input(files=[A]))
    two = await _bind(_make_input(files=[A, B]))

    assert one["image"] == DATA[A]
    assert two["image"] == [DATA[A], DATA[B]]
    assert (
        _helper_logs(caplog)
        == ["Replicate model owner/model gives no type for its input image"] * 2
    )


@pytest.mark.asyncio
async def test_no_files_returns_inputs_unchanged(replicate):
    original = {"prompt": "hi", "num_outputs": 1}
    input_data = _make_input(model_inputs=dict(original))

    result = await _bind(input_data)

    assert result == original
    # The returned dict must be a copy, not the schema's own dict.
    assert result is not input_data.model_inputs
    # And no schema is read for it.
    assert replicate.requests == []


@pytest.mark.asyncio
async def test_files_override_same_named_model_input(store):
    input_data = _make_input(model_inputs={"image": "stale-value"}, files=[A])

    result = await _bind(input_data)

    assert result["image"] == DATA[A]


@pytest.mark.asyncio
async def test_files_total_size_is_limited(replicate):
    replicate.schemas = _schemas({"image": FILES})
    input_data = _make_input(files=["workspace://a"] * 50)
    store = AsyncMock(return_value="data:image/png;base64," + "A" * 18)

    with (
        patch("backend.blocks.replicate.replicate_block.store_media_file", new=store),
        patch("backend.util.file.MAX_TOTAL_FILE_SIZE_BYTES", 100),
        pytest.raises(ValueError, match="Files too large"),
    ):
        await _bind(input_data)

    assert store.await_count == 3


@pytest.mark.asyncio
async def test_files_that_each_fit_may_together_pass_the_file_limit(replicate):
    replicate.schemas = _schemas({"image": FILES})
    input_data = _make_input(files=["workspace://a", "workspace://b"])
    clip = "data:video/mp4;base64," + "A" * 38  # 60 characters

    with (
        patch(
            "backend.blocks.replicate.replicate_block.store_media_file",
            new=AsyncMock(return_value=clip),
        ),
        patch("backend.util.file.MAX_FILE_SIZE_BYTES", 100),
        patch("backend.util.file.MAX_TOTAL_FILE_SIZE_BYTES", 500),
    ):
        result = await _bind(input_data)

    assert result[input_data.file_input_field] == [clip, clip]
