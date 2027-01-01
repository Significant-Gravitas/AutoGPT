"""A Jev call with an image beside its state, and one without, which is sent as it always
was: Jev's rubric was measured on text alone."""

import json
import uuid

import httpx2
import pytest
from typesafe_sdk import Noul

from backend.blocks.typesafe import _client
from backend.blocks.typesafe._budget import prepare_state
from backend.blocks.typesafe._client_test import mock_transport
from backend.blocks.typesafe._images import IMAGE_TOKENS, IMAGES_HEADER, JevImage

_ANSWER = (
    b'{"model": "jev-latest", "answers": {"yes": {"type":"noul","noul":0.82}},'
    b' "usage": {"input_tokens":1,"output_tokens":1}}'
)
_STATE = "The rubric.\n\nThe call: “click”."
_QUESTIONS = {"yes": Noul(instructions="Yes?")}
_IMAGE = JevImage(format="png", data_base64="aW1hZ2UgYnl0ZXM=")


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[httpx2.Request]:
    requests: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        headers = {"x-typesafe-request-id": "req-1"}
        return httpx2.Response(200, content=_ANSWER, headers=headers)

    mock_transport(monkeypatch, handler)
    return requests


async def test_without_an_image_the_request_is_what_it_always_was(sent):
    """The bytes and the headers as the gate sent them before images could go along."""
    result = await _client.call_jev("key", _STATE, _QUESTIONS, model="jev-latest")

    (request,) = sent
    assert request.content == (
        b'{"state":"The rubric.\\n\\nThe call: \xe2\x80\x9cclick\xe2\x80\x9d.",'
        b'"model":"jev-latest","questions":{"yes":{"type":"noul","instructions":'
        b'"Yes?"}}}'
    )
    assert sorted(request.headers.keys()) == [
        "accept",
        "accept-encoding",
        "authorization",
        "connection",
        "content-length",
        "content-type",
        "host",
        "user-agent",
        "x-typesafe-runtime",
        "x-typesafe-sdk",
    ]
    assert result.answers["yes"]["noul"] == 0.82


async def test_an_image_goes_beside_the_state_as_an_asset_it_names(sent):
    result = await _client.call_jev(
        "key", _STATE, _QUESTIONS, model="jev-latest", image=_IMAGE
    )

    (request,) = sent
    assert request.headers[IMAGES_HEADER] == "true"
    body = json.loads(request.content)
    text, reference = body["state"]
    assert text == _STATE
    assert str(uuid.UUID(reference)) == reference
    assert body["assets"] == {
        reference: {"type": "image", "format": "png", "data_base64": "aW1hZ2UgYnl0ZXM="}
    }
    assert (body["model"], body["questions"]) == (
        "jev-latest",
        {"yes": {"type": "noul", "instructions": "Yes?"}},
    )
    assert result.answers["yes"]["noul"] == 0.82


async def test_each_image_is_named_anew(sent):
    for _ in range(2):
        await _client.call_jev("key", _STATE, _QUESTIONS, image=_IMAGE)

    first, second = (json.loads(request.content)["state"][1] for request in sent)
    assert first != second


def test_the_text_beside_an_image_leaves_room_for_it():
    """An image counts as input tokens, which the text's budget keeps free."""
    too_long = "x" * 40_000

    alone = prepare_state(too_long, _QUESTIONS)
    beside = prepare_state(too_long, _QUESTIONS, reserve=IMAGE_TOKENS)

    assert alone.truncated and beside.truncated
    assert len(alone.state) - len(beside.state) == IMAGE_TOKENS
    assert not prepare_state(alone.state, _QUESTIONS).truncated
    assert prepare_state(alone.state, _QUESTIONS, reserve=IMAGE_TOKENS).truncated
