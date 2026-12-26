"""The addon's hooks against mitmproxy's own test flows: what the e2e suites
cannot reach over a hand-written HTTP/1 client (websockets, HTTP/2 framing)
and the body buffer on its own."""

import gzip
import json
import logging
from types import SimpleNamespace
from typing import Any

import brotli
import pytest
from mitmproxy import http
from mitmproxy.options import Options
from mitmproxy.proxy import layers
from mitmproxy.proxy.context import Context
from mitmproxy.proxy.layers.http import HTTPMode
from mitmproxy.test import tflow
from OpenSSL import SSL
from wsproto.frame_protocol import Opcode

from swap_proxy.addon import (
    MAX_BODY_BYTES,
    MAX_DECODED_BYTES,
    BufferedBody,
    ClosingLayer,
    SwapProxyAddon,
    known_size,
    refuse_brotli,
)
from swap_proxy.egress import EgressGuard
from swap_proxy.owners import Owner, OwnerDirectory
from swap_proxy.quota import QuotaVerdict
from swap_proxy.source import SourceUnavailable
from swap_proxy.swap import Credential

TOKEN = "ghp_userAsecretvalue0001"
HOST = "api.github.com"


class Source:
    """*down* makes every value lookup fail, *bindings_down* the table too."""

    def __init__(self):
        self.token: str | None = TOKEN
        self.down = self.bindings_down = False
        self.anywhere = False  # the credential's ``swap_anywhere``

    async def bound_names(self, host):
        if self.bindings_down:
            raise SourceUnavailable("bindings")
        return {"github"} if host == HOST else set()

    async def resolve(self, user_id, name, host, box):
        if self.down:
            raise SourceUnavailable("resolve")
        if self.token is None:
            return None
        return Credential(
            "github",
            {"access_token": self.token},
            (HOST,),
            swap_anywhere=self.anywhere,
        )


class NoRedis:
    async def get(self, name):
        return None


def addon_for(
    flow: http.HTTPFlow,
    swaps: bool = True,
    source: Source | None = None,
    anywhere: bool = False,
    quota: Any = None,
) -> SwapProxyAddon:
    source = source or Source()
    source.anywhere = anywhere
    addon = SwapProxyAddon(
        OwnerDirectory(NoRedis()), source, EgressGuard(), quota=quota
    )
    addon._owners[flow.client_conn] = Owner(
        "session:s-a", "user-a", "sb-1", swaps, box="box-0123456789abcdef"
    )
    flow.request.host, flow.request.scheme = HOST, "https"
    flow.request.headers["host"] = HOST
    flow.server_conn.sni = HOST
    return addon


def audit(caplog) -> list[tuple]:
    return [
        (line["event"], line.get("placeholder") or line.get("reason"))
        for line in (
            json.loads(r.message)
            for r in caplog.records
            if r.name == "swap_proxy.audit"
        )
    ]


# ------------------------------------------------------------ websockets


def websocket_flow(text: str, from_client: bool) -> http.HTTPFlow:
    flow = tflow.twebsocketflow()
    assert flow.websocket is not None
    message = flow.websocket.messages[-1]
    message.from_client, message.content = from_client, text.encode()
    return flow


def last_message(flow: http.HTTPFlow) -> str:
    assert flow.websocket is not None
    return flow.websocket.messages[-1].content.decode()


async def test_a_placeholder_in_a_frame_from_the_box_is_swapped(caplog):
    flow = websocket_flow('{"auth": "hsurr:github"}', from_client=True)
    addon = addon_for(flow, anywhere=True)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.websocket_message(flow)
    assert last_message(flow) == '{"auth": "%s"}' % TOKEN
    assert audit(caplog) == [("swapped", "hsurr:github")]


async def test_a_token_echoed_in_a_frame_from_the_server_is_scrubbed(caplog):
    flow = websocket_flow('{"ack": "%s"}' % TOKEN, from_client=False)
    addon = addon_for(flow)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.websocket_message(flow)
    assert last_message(flow) == '{"ack": "hsurr:github"}'
    assert audit(caplog) == [("scrubbed", None)]
    assert TOKEN not in caplog.text


async def test_a_placeholder_in_a_frame_from_the_server_is_not_swapped():
    """The swap is for what the box sends out, never for what comes back."""
    flow = websocket_flow("hsurr:github", from_client=False)
    await addon_for(flow).websocket_message(flow)
    assert last_message(flow) == "hsurr:github"


@pytest.mark.parametrize("from_client", [True, False])
async def test_frames_of_a_box_that_does_not_swap_are_left_alone(from_client):
    text = "hsurr:github" if from_client else TOKEN
    flow = websocket_flow(text, from_client)
    await addon_for(flow, swaps=False).websocket_message(flow)
    assert last_message(flow) == text


async def test_a_binary_frame_is_left_alone():
    flow = websocket_flow(TOKEN, from_client=False)
    assert flow.websocket is not None
    flow.websocket.messages[-1].type = Opcode.BINARY
    await addon_for(flow).websocket_message(flow)
    assert last_message(flow) == TOKEN


# ------------------------------------------------------------ the body buffer


def buffered(limit=10, release=True):
    reasons: list[str] = []

    def overflow(reason):
        reasons.append(reason)
        return release

    return BufferedBody(limit, lambda body: body.upper(), overflow), reasons


def test_a_body_is_held_until_its_end_and_released_transformed():
    body, reasons = buffered()
    # Lists, never b"": an empty chunk on the wire ends a chunked body.
    assert [body(b"abc"), body(b"def"), body(b"")] == [[], [], [b"ABCDEF"]]
    assert reasons == []


def test_an_empty_body_sends_nothing():
    body, _ = buffered()
    assert body(b"") == []


def test_past_the_limit_a_request_body_is_released_as_it_was():
    body, reasons = buffered(limit=4, release=True)
    assert body(b"abc") == []
    assert body(b"def") == [b"abc", b"def"]
    assert body(b"ghi") == [b"ghi"] and body(b"") == []
    assert reasons == ["body-too-large"]


def test_past_the_limit_a_response_body_is_withheld_for_good():
    body, reasons = buffered(limit=4, release=False)
    assert [body(b"abc"), body(b"def"), body(b"ghi"), body(b"")] == [[], [], [], []]
    assert reasons == ["body-too-large"]


def test_data_after_the_end_marker_is_not_transformed_in_two_halves():
    """An empty DATA frame mid-body looks like the end.  A value split around
    it would survive two separate scrubs, so the rest is refused."""
    body, reasons = buffered(limit=100, release=False)
    assert body(b"ghp_userAsecr") == [] and body(b"") == [b"GHP_USERASECR"]
    assert body(b"etvalue0001") == []
    assert reasons == ["data-after-end"]


# ------------------------------------------------------------ what is known early


def test_the_size_of_a_body_is_known_only_when_its_framing_says_so():
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    flow.request.headers["content-length"] = "12"
    assert known_size(flow.request, None) == 12
    flow.response.headers["content-length"] = "7"
    assert known_size(flow.request, flow.response) == 7
    del flow.response.headers["content-length"]
    flow.response.headers["transfer-encoding"] = "chunked"
    assert known_size(flow.request, flow.response) is None
    del flow.response.headers["transfer-encoding"]
    assert known_size(flow.request, flow.response) is None  # read until close
    flow.request.headers["content-length"] = "nonsense"
    assert known_size(flow.request, None) is None


def test_http2_without_a_length_is_unknown_not_empty():
    flow = tflow.tflow()
    flow.request.http_version = "HTTP/2.0"
    flow.request.headers.pop("content-length", None)
    assert known_size(flow.request, None) is None


# ------------------------------------------------------------ the header hooks


async def test_an_http2_upload_without_a_length_is_swapped_head_first_then_body(
    caplog,
):
    flow = tflow.tflow()
    addon = addon_for(flow, anywhere=True)
    flow.request.http_version = "HTTP/2.0"
    flow.request.headers.pop("content-length", None)
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    flow.request.headers["content-type"] = "application/json"
    flow.request.raw_content = None
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        # The head is final before the body exists.
        assert flow.request.headers["authorization"] == f"Bearer {TOKEN}"
        stream = flow.request.stream
        assert isinstance(stream, BufferedBody)
        sent = [*stream(b'{"t": "hsurr:gi'), *stream(b'thub"}'), *stream(b"")]
        await addon.request(flow)  # fires after the bytes left: must add nothing
    assert b"".join(sent) == b'{"t": "%s"}' % TOKEN.encode()
    assert audit(caplog) == [("swapped", "hsurr:github")] * 2


async def test_a_gzipped_response_without_a_length_is_scrubbed_inside_its_encoding(
    caplog,
):
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    addon = addon_for(flow)
    flow.response.headers["content-type"] = "application/json"
    flow.response.headers["content-encoding"] = "gzip"
    flow.response.text = '{"echo": "%s"}' % TOKEN
    wire = flow.response.raw_content or b""
    del flow.response.headers["content-length"]
    flow.response.headers["transfer-encoding"] = "chunked"
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.responseheaders(flow)
        stream = flow.response.stream
        assert isinstance(stream, BufferedBody)
        sent = [*stream(wire[:9]), *stream(wire[9:]), *stream(b"")]
    seen = flow.response.copy()
    seen.raw_content = b"".join(sent)
    assert seen.text == '{"echo": "hsurr:github"}'
    assert audit(caplog) == [("scrubbed", None)]


async def test_a_response_that_outgrows_the_buffer_kills_the_flow(caplog):
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    addon = addon_for(flow)
    flow.live = True
    flow.response.headers["content-type"] = "text/plain"
    del flow.response.headers["content-length"]
    flow.response.headers["transfer-encoding"] = "chunked"
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.responseheaders(flow)
        stream = flow.response.stream
        assert isinstance(stream, BufferedBody)
        assert stream(b"x" * MAX_BODY_BYTES) == []
        assert stream(TOKEN.encode()) == [] and stream(b"") == []
    assert flow.error is not None and not flow.killable
    assert audit(caplog) == [("refused-response", "too-large-to-scrub")]


async def test_a_response_with_data_after_its_end_is_audited_as_such(caplog):
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    addon = addon_for(flow)
    flow.live = True
    flow.response.headers["content-type"] = "text/plain"
    del flow.response.headers["content-length"]
    flow.response.headers["transfer-encoding"] = "chunked"
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.responseheaders(flow)
        stream = flow.response.stream
        assert isinstance(stream, BufferedBody)
        for chunk in (b"abc", b"", b"def"):
            stream(chunk)
    assert flow.error is not None
    assert audit(caplog) == [("refused-response", "data-after-end")]


@pytest.mark.parametrize("content_type", ["image/png", "application/zip"])
async def test_a_binary_response_is_left_to_stream(content_type):
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    addon = addon_for(flow)
    flow.response.headers["content-type"] = content_type
    flow.response.headers["content-length"] = str(MAX_BODY_BYTES * 4)
    await addon.responseheaders(flow)
    assert flow.response.stream is False and flow.error is None


async def test_a_box_that_does_not_swap_has_no_response_refused():
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    addon = addon_for(flow, swaps=False)
    flow.response.headers["content-type"] = "text/plain"
    flow.response.headers["content-length"] = str(MAX_BODY_BYTES * 4)
    await addon.responseheaders(flow)
    assert flow.response.stream is False and flow.error is None


# ------------------------------------------------------------ what a body decodes to
#
# MAX_BODY_BYTES counts bytes on the wire.  A few kilobytes of gzip can stand
# for far more, decoded on the event loop every box shares.

BOMB = gzip.compress(
    b'{"echo": "%s", "pad": "' % TOKEN.encode() + bytes(2 * MAX_DECODED_BYTES)
)


@pytest.fixture
def no_unbounded_decode(monkeypatch):
    """mitmproxy's own decode has no bound: a bomb must never reach it."""

    def decode(*args, **kwargs):
        raise AssertionError("decoded without a bound")

    monkeypatch.setattr("mitmproxy.http.encoding.decode", decode)


def test_the_bomb_is_small_on_the_wire():
    assert len(BOMB) < MAX_BODY_BYTES // 50


def bombed_response(chunked: bool) -> http.HTTPFlow:
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    flow.live = True
    flow.response.headers["content-type"] = "application/json"
    flow.response.headers["content-encoding"] = "gzip"
    if chunked:
        del flow.response.headers["content-length"]
        flow.response.headers["transfer-encoding"] = "chunked"
    else:
        flow.response.raw_content = BOMB
        flow.response.headers["content-length"] = str(len(BOMB))
    return flow


async def test_a_response_with_a_length_that_decodes_past_the_cap_is_refused(
    caplog, no_unbounded_decode
):
    flow = bombed_response(chunked=False)
    assert flow.response is not None
    addon = addon_for(flow)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.responseheaders(flow)
        assert flow.response.stream is False  # small on the wire: held whole
        await addon.response(flow)
    assert_withheld(flow)
    assert audit(caplog) == [("refused-response", "decoded-too-large")]


async def test_a_held_response_that_decodes_past_the_cap_is_refused(
    caplog, no_unbounded_decode
):
    flow = bombed_response(chunked=True)
    assert flow.response is not None
    addon = addon_for(flow)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.responseheaders(flow)
        stream = flow.response.stream
        assert isinstance(stream, BufferedBody)
        assert [*stream(BOMB[:100]), *stream(BOMB[100:]), *stream(b"")] == []
    assert flow.error is not None and not flow.killable
    assert audit(caplog) == [("refused-response", "decoded-too-large")]


@pytest.mark.parametrize("encoding", ["compress", "gzip, br"])
async def test_a_response_in_an_encoding_that_cannot_be_bounded_is_refused(
    caplog, encoding
):
    flow = bombed_response(chunked=False)
    assert flow.response is not None
    flow.response.headers["content-encoding"] = encoding
    addon = addon_for(flow)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.response(flow)
    assert_withheld(flow)
    assert audit(caplog) == [("refused-response", "undecodable-encoding")]


async def test_a_box_with_nothing_to_scrub_gets_its_bomb_untouched(
    caplog, no_unbounded_decode
):
    """No value of this owner's can be in it, so it is not the proxy's to read."""
    flow = bombed_response(chunked=False)
    assert flow.response is not None
    addon = addon_for(flow, swaps=False)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.response(flow)
    assert flow.error is None and flow.response.raw_content == BOMB
    assert audit(caplog) == []


def bombed_request(chunked: bool) -> http.HTTPFlow:
    flow = tflow.tflow()
    flow.request.method = "POST"
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    flow.request.headers["content-type"] = "application/json"
    flow.request.headers["content-encoding"] = "gzip"
    if chunked:
        flow.request.headers.pop("content-length", None)
        flow.request.headers["transfer-encoding"] = "chunked"
        flow.request.raw_content = None
    else:
        flow.request.raw_content = BOMB
        flow.request.headers["content-length"] = str(len(BOMB))
    return flow


async def test_a_request_body_that_decodes_past_the_cap_goes_out_as_it_is(
    caplog, no_unbounded_decode
):
    flow = bombed_request(chunked=False)
    addon = addon_for(flow, anywhere=True)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        await addon.request(flow)
    assert flow.error is None and flow.request.raw_content == BOMB
    # The head is still swapped; no swap is claimed for the body.
    assert flow.request.headers["authorization"] == f"Bearer {TOKEN}"
    assert audit(caplog) == [
        ("body-not-swapped", "decoded-too-large"),
        ("swapped", "hsurr:github"),
    ]


async def test_a_held_request_body_that_decodes_past_the_cap_goes_out_as_it_is(
    caplog, no_unbounded_decode
):
    flow = bombed_request(chunked=True)
    addon = addon_for(flow, anywhere=True)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        stream = flow.request.stream
        assert isinstance(stream, BufferedBody)
        sent = [*stream(BOMB[:100]), *stream(BOMB[100:]), *stream(b"")]
    assert b"".join(sent) == BOMB
    assert audit(caplog) == [
        ("swapped", "hsurr:github"),
        ("body-not-swapped", "decoded-too-large"),
    ]


async def test_a_gzipped_request_body_within_the_cap_is_swapped_inside_its_encoding(
    caplog, no_unbounded_decode
):
    flow = tflow.tflow()
    addon = addon_for(flow, anywhere=True)
    flow.request.method = "POST"
    flow.request.headers["content-type"] = "application/json"
    flow.request.headers["content-encoding"] = "gzip"
    flow.request.raw_content = gzip.compress(b'{"token": "hsurr:github"}')
    flow.request.headers["content-length"] = str(len(flow.request.raw_content))
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        await addon.request(flow)
    sent = gzip.decompress(flow.request.raw_content or b"")
    assert json.loads(sent) == {"token": TOKEN}
    assert flow.request.headers["content-length"] == str(len(flow.request.raw_content))
    assert audit(caplog) == [("swapped", "hsurr:github")]


async def test_a_token_in_the_second_gzip_member_of_a_response_is_scrubbed(caplog):
    """A client decodes every member; the scrub must see every member too."""
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    addon = addon_for(flow)
    flow.response.headers["content-type"] = "application/json"
    flow.response.headers["content-encoding"] = "gzip"
    flow.response.raw_content = gzip.compress(b'{"a": "') + gzip.compress(
        b'%s"}' % TOKEN.encode()
    )
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.response(flow)
    assert gzip.decompress(flow.response.raw_content or b"") == b'{"a": "hsurr:github"}'
    assert audit(caplog) == [("scrubbed", None)]


async def test_a_response_with_data_after_its_gzip_stream_is_refused(caplog):
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    addon = addon_for(flow)
    flow.live = True
    flow.response.headers["content-type"] = "application/json"
    flow.response.headers["content-encoding"] = "gzip"
    flow.response.raw_content = gzip.compress(b"{}") + TOKEN.encode()
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.response(flow)
    assert_withheld(flow)
    assert audit(caplog) == [("refused-response", "undecodable-encoding")]


# ------------------------------------------------------------ the backend is down
#
# An empty answer is not the same as "cannot say".  Scrubbing with nothing
# would pass an echoed value on as if it had been scrubbed.


def text_response(body: bytes, *, chunked: bool = False) -> http.HTTPFlow:
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    flow.live = True
    flow.response.headers["content-type"] = "application/json"
    flow.response.raw_content = body
    if chunked:
        del flow.response.headers["content-length"]
        flow.response.headers["transfer-encoding"] = "chunked"
    else:
        flow.response.headers["content-length"] = str(len(body))
    return flow


def assert_withheld(flow: http.HTTPFlow, answered: int = 200) -> None:
    """The box reads that the request was sent, and nothing of the answer."""
    assert flow.error is None and flow.response is not None
    assert flow.response.status_code == 424
    assert set(flow.response.headers) == {"content-type", "content-length"}
    if callable(flow.response.stream):
        chunks = [flow.response.stream(c) for c in (TOKEN.encode(), b"more", b"")]
        said = b"".join(b"".join(c) for c in chunks if not isinstance(c, bytes))
    else:
        said = flow.response.raw_content or b""
    assert len(said) == int(flow.response.headers["content-length"])
    assert f"may have gone through (the service answered {answered})" in said.decode()
    assert TOKEN.encode() not in said


@pytest.mark.parametrize("which", ["down", "bindings_down"])
async def test_a_response_the_backend_cannot_vouch_for_is_refused(caplog, which):
    source = Source()
    setattr(source, which, True)
    flow = text_response(b'{"echo": "%s"}' % TOKEN.encode())
    addon = addon_for(flow, source=source)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.responseheaders(flow)
        await addon.response(flow)
    assert_withheld(flow)
    assert audit(caplog) == [("refused-response", "resolver-unavailable")]


async def test_a_response_without_a_length_is_refused_before_its_body(caplog):
    source = Source()
    source.down = True
    flow = text_response(b"", chunked=True)
    addon = addon_for(flow, source=source)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.responseheaders(flow)
    assert flow.response is not None and callable(flow.response.stream)
    assert_withheld(flow)
    assert audit(caplog) == [("refused-response", "resolver-unavailable")]


async def test_a_value_the_box_stored_earlier_is_not_read_back_during_an_outage():
    """The read carries no placeholder, so nothing was swapped into it; the
    value came from an earlier write.  Only the lookup could have caught it."""
    source = Source()
    source.down = True
    flow = text_response(b'{"gist": "%s"}' % TOKEN.encode())
    flow.request.headers.pop("authorization", None)
    await addon_for(flow, source=source).response(flow)
    assert_withheld(flow)


@pytest.mark.parametrize(
    "body, swaps", [(b"", True), (b'{"echo": "%s"}' % TOKEN.encode(), False)]
)
async def test_an_outage_refuses_nothing_there_is_nothing_to_scrub_in(body, swaps):
    """An empty body, or a box that never gets swaps: no value of the user's
    can have reached either, so an outage is no reason to cut it off."""
    source = Source()
    source.down = source.bindings_down = True
    flow = text_response(body)
    addon = addon_for(flow, swaps=swaps, source=source)
    await addon.responseheaders(flow)
    await addon.response(flow)
    assert flow.error is None
    assert flow.response is not None and flow.response.raw_content == body


async def test_a_frame_from_the_server_the_backend_cannot_vouch_for_is_dropped(
    caplog,
):
    source = Source()
    source.down = True
    flow = websocket_flow('{"ack": "%s"}' % TOKEN, from_client=False)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon_for(flow, source=source).websocket_message(flow)
    assert flow.websocket is not None and flow.websocket.messages[-1].dropped
    assert audit(caplog) == [("refused-message", "resolver-unavailable")]


async def test_during_an_outage_a_request_still_goes_out_unswapped(caplog):
    source = Source()
    source.down = True
    flow = tflow.tflow()
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon_for(flow, source=source).request(flow)
    assert flow.error is None
    assert flow.request.headers["authorization"] == "Bearer hsurr:github"
    assert audit(caplog) == [("refused", "hsurr:github")]


async def test_a_value_swapped_into_the_request_is_scrubbed_after_it_is_rotated(
    caplog,
):
    """Rotated or disconnected between the request and its response: the
    lookup no longer knows the old value, the flow still does."""
    source = Source()
    flow = text_response(b'{"echo": "%s"}' % TOKEN.encode())
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    addon = addon_for(flow, source=source)
    await addon.request(flow)
    assert flow.request.headers["authorization"] == f"Bearer {TOKEN}"
    source.token = None  # disconnected
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.response(flow)
    assert flow.response is not None
    assert flow.response.raw_content == b'{"echo": "hsurr:github"}'
    assert audit(caplog) == [("scrubbed", None)]


# ------------------------------------------------------------ one of two that fails
#
# A box was granted two connections for one host, and the backend can't refresh
# or read one of them.

OTHER = "ghp_userAothervalue0002"


class TwoConnections(Source):
    """B works.  A's value is only known for the scrub, or, with *incomplete*, not
    at all."""

    def __init__(self, incomplete: bool = False):
        super().__init__()
        self.incomplete = incomplete

    async def resolve(self, user_id, name, host, box):
        return Credential(
            "github",
            {"b": TOKEN},
            (HOST,),
            scrub_only={} if self.incomplete else {"a": OTHER},
            incomplete=self.incomplete,
        )


@pytest.mark.parametrize("incomplete", [False, True])
async def test_one_failing_connection_does_not_stop_the_others_swap(caplog, incomplete):
    flow = tflow.tflow()
    flow.request.headers["authorization"] = "Bearer hsurr:github:b"
    addon = addon_for(flow, source=TwoConnections(incomplete))
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        await addon.request(flow)
    assert flow.request.headers["authorization"] == f"Bearer {TOKEN}"
    assert audit(caplog) == [("swapped", "hsurr:github:b")]


async def test_a_value_only_to_be_scrubbed_is_never_swapped_in(caplog):
    flow = tflow.tflow()
    flow.request.headers["authorization"] = "Bearer hsurr:github:a"
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon_for(flow, source=TwoConnections()).request(flow)
    assert flow.request.headers["authorization"] == "Bearer hsurr:github:a"
    assert audit(caplog) == [("refused", "hsurr:github")]
    assert '"reason": "no-token"' in caplog.text


@pytest.mark.parametrize("chunked", [False, True])
async def test_the_failing_connections_value_is_scrubbed_beside_the_others(chunked):
    """From an earlier request: this one carries no placeholder."""
    body = b'{"a": "%s", "b": "%s"}' % (OTHER.encode(), TOKEN.encode())
    flow = text_response(b"" if chunked else body, chunked=chunked)
    addon = addon_for(flow, source=TwoConnections())
    await addon.responseheaders(flow)
    assert flow.response is not None
    if chunked:
        stream = flow.response.stream
        assert isinstance(stream, BufferedBody)
        got = b"".join([*stream(body[:20]), *stream(body[20:]), *stream(b"")])
    else:
        await addon.response(flow)
        got = flow.response.raw_content
    assert flow.error is None
    assert got == b'{"a": "hsurr:github:a", "b": "hsurr:github:b"}'


@pytest.mark.parametrize("chunked", [False, True])
async def test_a_response_is_refused_when_the_answer_is_incomplete(caplog, chunked):
    """A write that went through says so with the provider's status."""
    flow = text_response(b'{"a": "%s"}' % OTHER.encode(), chunked=chunked)
    assert flow.response is not None
    flow.response.status_code = 201
    addon = addon_for(flow, source=TwoConnections(incomplete=True))
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.responseheaders(flow)
        if not chunked:
            await addon.response(flow)
    assert_withheld(flow, answered=201)
    assert audit(caplog) == [("refused-response", "resolver-unavailable")]


async def test_a_refused_response_too_large_to_hold_ends_the_exchange():
    flow = text_response(b"")
    assert flow.response is not None
    flow.response.headers["content-length"] = str(MAX_BODY_BYTES + 1)
    addon = addon_for(flow, source=TwoConnections(incomplete=True))
    await addon.responseheaders(flow)
    assert flow.error is not None and not flow.killable


async def test_a_frame_from_the_server_is_scrubbed_or_dropped_likewise():
    text = '{"a": "%s"}' % OTHER
    flow = websocket_flow(text, from_client=False)
    await addon_for(flow, source=TwoConnections()).websocket_message(flow)
    assert last_message(flow) == '{"a": "hsurr:github:a"}'

    flow = websocket_flow(text, from_client=False)
    await addon_for(flow, source=TwoConnections(True)).websocket_message(flow)
    assert flow.websocket is not None and flow.websocket.messages[-1].dropped


# ------------------------------------------------------------ what gets opened


@pytest.mark.parametrize(
    "sni, bindings_down, swaps, outcome",
    [
        (HOST, False, True, "opened"),
        # Bound: opened, so a stray placeholder is audited.
        (HOST, False, False, "opened"),
        ("example.com", False, True, "passed"),
        # No table yet: unknown whether bound.  Opened only where a response
        # could hold a value of the owner's, so that it is refused.
        ("example.com", True, True, "opened"),
        ("example.com", True, False, "passed"),
        # No name: nothing that comes back could be judged.  Refused for a
        # box that gets swaps, passed through for any other.
        (None, False, True, "refused"),
        (None, True, True, "refused"),
        (None, False, False, "passed"),
    ],
)
async def test_which_connections_are_opened(caplog, sni, bindings_down, swaps, outcome):
    flow = tflow.tflow()
    source = Source()
    source.bindings_down = bindings_down
    addon = addon_for(flow, swaps=swaps, source=source)
    context = SimpleNamespace(client=flow.client_conn)
    hello: Any = SimpleNamespace(
        client_hello=SimpleNamespace(sni=sni), context=context, ignore_connection=False
    )
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.tls_clienthello(hello)
    start: Any = SimpleNamespace(context=context, ssl_conn=object())
    addon.tls_start_client(start)
    seen = (
        "passed"
        if hello.ignore_connection
        else "refused" if isinstance(start.ssl_conn, SSL.Connection) else "opened"
    )
    assert seen == outcome
    refusals = [("refused-connection", "no-sni")] if outcome == "refused" else []
    assert audit(caplog) == refusals


@pytest.mark.parametrize(
    "host, swaps, killed",
    [
        ("140.82.112.5", True, True),
        ("[2606:50c0:8000::154]", True, True),
        ("140.82.112.5", False, False),
        ("api.github.com", True, False),
    ],
)
async def test_plain_http_by_address_is_refused_for_a_box_that_swaps(
    caplog, host, swaps, killed
):
    flow = tflow.tflow()
    addon = addon_for(flow, swaps=swaps)
    flow.request.scheme = "http"
    flow.request.host = host.strip("[]")
    flow.request.headers["host"] = host
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
    assert (flow.error is not None) is killed
    assert audit(caplog) == ([("refused-request", "no-sni")] if killed else [])


# ------------------------------------------------------------ Authorization only
#
# The default.  Nothing sets ``swap_anywhere`` yet, so this is what runs.


async def test_a_frame_from_the_box_is_not_swapped_by_default(caplog):
    flow = websocket_flow('{"auth": "hsurr:github"}', from_client=True)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon_for(flow).websocket_message(flow)
    assert last_message(flow) == '{"auth": "hsurr:github"}'
    assert audit(caplog) == [("refused", "hsurr:github")]


async def test_a_request_body_is_not_swapped_by_default_and_the_header_is(caplog):
    flow = tflow.tflow()
    flow.request.method = "POST"
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    flow.request.headers["content-type"] = "application/json"
    flow.request.content = b'{"content": "hsurr:github"}'
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon_for(flow).request(flow)
    assert flow.request.headers["authorization"] == f"Bearer {TOKEN}"
    assert flow.request.content == b'{"content": "hsurr:github"}'
    lines = [
        json.loads(r.message) for r in caplog.records if r.name == "swap_proxy.audit"
    ]
    assert [(x["event"], x.get("reason")) for x in lines] == [
        ("swapped", None),
        ("refused", "outside-authorization"),
    ]


async def test_a_request_body_is_not_held_back_by_default():
    """Nothing can be swapped into it, so it streams as it arrives."""
    flow = tflow.tflow()
    flow.request.method = "POST"
    flow.request.http_version = "HTTP/2.0"
    flow.request.headers.pop("content-length", None)
    flow.request.headers["content-type"] = "application/json"
    flow.request.raw_content = None
    await addon_for(flow).requestheaders(flow)
    assert not isinstance(flow.request.stream, BufferedBody)
    await addon_for(flow, anywhere=True).requestheaders(flow)
    assert isinstance(flow.request.stream, BufferedBody)


# ------------------------------------------------------------ Brotli


@pytest.mark.parametrize(
    "offered, sent",
    [
        ("gzip, deflate, br, zstd", "gzip, deflate, zstd, br;q=0"),
        ("br;q=1.0, gzip;q=0.8", "gzip;q=0.8, br;q=0"),
        ("BR", "br;q=0"),
        ("*", "*, br;q=0"),
        ("gzip", "gzip, br;q=0"),
    ],
)
def test_brotli_is_taken_out_of_the_codings_a_request_offers(offered, sent):
    headers = http.Headers(accept_encoding=offered)
    refuse_brotli(headers)
    assert headers.get_all("accept-encoding") == [sent]


def test_codings_offered_on_several_lines_become_one():
    headers = http.Headers([(b"accept-encoding", b"gzip"), (b"accept-encoding", b"br")])
    refuse_brotli(headers)
    assert headers.get_all("accept-encoding") == ["gzip, br;q=0"]


@pytest.fixture
def no_brotli_decoder(monkeypatch):
    """Ours or mitmproxy's: both look the decoder up when they decode."""

    def decoder(*args, **kwargs):
        raise AssertionError("a Brotli decoder ran")

    monkeypatch.setattr(brotli, "Decompressor", decoder)
    monkeypatch.setattr(brotli, "decompress", decoder)


def test_a_request_that_offers_no_codings_is_asked_for_no_brotli():
    """No header means any coding; ``br;q=0`` alone leaves only identity."""
    headers = http.Headers()
    refuse_brotli(headers)
    assert headers.get_all("accept-encoding") == ["br;q=0"]


@pytest.mark.parametrize("swaps, sent", [(True, "gzip, br;q=0"), (False, "gzip, br")])
async def test_only_a_box_that_gets_swaps_asks_for_no_brotli(swaps, sent):
    flow = tflow.tflow()
    addon = addon_for(flow, swaps=swaps)
    flow.request.headers["accept-encoding"] = "gzip, br"
    await addon.requestheaders(flow)
    assert flow.request.headers["accept-encoding"] == sent


@pytest.mark.parametrize(
    "bindings_down, sent", [(False, "br, identity;q=0"), (True, "identity;q=0, br;q=0")]
)
async def test_a_host_with_nothing_bound_gets_the_codings_the_box_offered(
    bindings_down, sent
):
    """Its response is never scrubbed, so nothing is refused for being
    Brotli.  While the bindings cannot be read the scrub refuses, so the
    header is rewritten then."""
    source = Source()
    source.bindings_down = bindings_down
    flow = tflow.tflow()
    addon = addon_for(flow, source=source)
    flow.request.host = flow.request.headers["host"] = "example.com"
    flow.server_conn.sni = "example.com"
    flow.request.headers["accept-encoding"] = "br, identity;q=0"
    await addon.requestheaders(flow)
    assert flow.request.headers["accept-encoding"] == sent


async def test_a_bound_sni_is_enough_to_ask_for_no_brotli():
    flow = tflow.tflow()
    addon = addon_for(flow)
    flow.request.host = flow.request.headers["host"] = "example.com"
    flow.request.headers["accept-encoding"] = "gzip, br"
    await addon.requestheaders(flow)
    assert flow.request.headers["accept-encoding"] == "gzip, br;q=0"


async def test_a_brotli_request_body_goes_out_as_it_is(caplog, no_brotli_decoder):
    """Not decoded, so not swapped; the head still is."""
    body = brotli.compress(b'{"token": "hsurr:github"}')
    flow = tflow.tflow()
    addon = addon_for(flow, anywhere=True)
    flow.request.method = "POST"
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    flow.request.headers["content-type"] = "application/json"
    flow.request.headers["content-encoding"] = "br"
    flow.request.raw_content = body
    flow.request.headers["content-length"] = str(len(body))
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        await addon.request(flow)
    assert flow.error is None and flow.request.raw_content == body
    assert flow.request.headers["authorization"] == f"Bearer {TOKEN}"
    assert audit(caplog) == [
        ("body-not-swapped", "undecodable-encoding"),
        ("swapped", "hsurr:github"),
    ]


BROTLI_ECHO = brotli.compress(b'{"a": "%s"}' % TOKEN.encode())


async def test_a_brotli_response_from_a_scrubbed_host_is_refused(
    caplog, no_brotli_decoder
):
    flow = text_response(BROTLI_ECHO)
    assert flow.response is not None
    flow.response.headers["content-encoding"] = "br"
    addon = addon_for(flow)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.responseheaders(flow)
        assert flow.response.stream is False  # held whole
        await addon.response(flow)
    assert_withheld(flow)
    assert audit(caplog) == [("refused-response", "undecodable-encoding")]


async def test_a_streamed_brotli_response_from_a_scrubbed_host_is_refused(
    caplog, no_brotli_decoder
):
    flow = text_response(b"", chunked=True)
    assert flow.response is not None
    flow.response.headers["content-encoding"] = "br"
    addon = addon_for(flow)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.responseheaders(flow)
        stream = flow.response.stream
        assert isinstance(stream, BufferedBody)
        sent = [*stream(BROTLI_ECHO[:10]), *stream(BROTLI_ECHO[10:]), *stream(b"")]
    assert b"".join(sent) == b""
    assert flow.error is not None
    assert audit(caplog) == [("refused-response", "undecodable-encoding")]


# ------------------------------------------------------------ bodies that do not decode


@pytest.mark.parametrize(
    "content_type, body",
    [
        # One stray byte in a body that says it is UTF-8.
        ("application/json; charset=utf-8", b'{"echo": "%s", "x": "\xff"}'),
        ("text/plain; charset=bogus", b"echo %s"),
        # Declared UTF-16, but the box can read the bytes as ASCII.
        ("text/plain; charset=utf-16", b"echo %s!"),
    ],
    ids=["stray byte", "unknown charset", "declared utf-16"],
)
async def test_a_body_that_does_not_decode_as_declared_is_still_scrubbed(
    caplog, content_type, body
):
    flow = text_response(body % TOKEN.encode())
    assert flow.response is not None
    flow.response.headers["content-type"] = content_type
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon_for(flow).response(flow)
    assert flow.error is None
    raw = flow.response.raw_content or b""
    assert TOKEN.encode() not in raw and b"hsurr:github" in raw
    assert flow.response.headers["content-length"] == str(len(raw))
    assert audit(caplog) == [("scrubbed", None)]


async def test_a_utf16_value_in_a_body_that_does_not_decode_is_scrubbed():
    body = "echo ".encode("utf-16-le") + TOKEN.encode("utf-16-le") + b"\x00"
    flow = text_response(body)
    assert flow.response is not None
    flow.response.headers["content-type"] = "text/plain; charset=utf-16-le"
    await addon_for(flow).response(flow)
    raw = flow.response.raw_content or b""
    assert TOKEN.encode("utf-16-le") not in raw
    assert "hsurr:github".encode("utf-16-le") in raw


# ------------------------------------------------------------ the target names the host too


@pytest.mark.parametrize(
    "authority, swapped",
    [
        ("", True),  # origin-form: Host alone names the host
        (HOST, True),
        (f"{HOST}:443", True),
        ("API.GitHub.com", True),
        ("evil.example", False),  # absolute-form to another origin
        ("evil.example:443", False),
        ("[::1]:443", False),
        ("not a host", False),
    ],
)
async def test_an_absolute_form_target_must_name_the_verified_host(
    caplog, authority, swapped
):
    """``GET https://evil.example/x`` with ``Host: api.github.com`` is
    forwarded as it is, and a front shared by many origins routes on the
    target: it must not carry the value there."""
    flow = tflow.tflow()
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    addon = addon_for(flow)
    flow.request.authority = authority
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.request(flow)
    sent = flow.request.headers["authorization"]
    assert (sent == f"Bearer {TOKEN}") is swapped
    if not swapped:
        lines = [
            json.loads(r.message)
            for r in caplog.records
            if r.name == "swap_proxy.audit"
        ]
        assert [x.get("reason") for x in lines] == ["unverified-destination"]


# ------------------------------------------------------------ raw relays


def next_layer_for(flow: http.HTTPFlow, chosen: str, intercepted: bool) -> Any:
    context = Context(flow.client_conn, Options())
    flow.client_conn.tls = intercepted
    layer: Any = {
        "tcp": layers.TCPLayer(context),
        "ignored": layers.TCPLayer(context, ignore=True),
        "http": layers.HttpLayer(context, HTTPMode.transparent),
    }[chosen]
    return SimpleNamespace(layer=layer, context=context)


@pytest.mark.parametrize(
    "chosen, intercepted, swaps, closed",
    [
        # Not HTTP inside TLS the proxy terminated: no raw relay for a box that
        # gets swaps, since nothing on a raw relay is scrubbed.
        ("tcp", True, True, True),
        ("tcp", True, False, False),
        # Never opened (ssh in the clear, say): left as it is.
        ("tcp", False, True, False),
        ("ignored", True, True, False),
        ("http", True, True, False),
    ],
)
async def test_a_raw_relay_inside_an_opened_connection_is_not_allowed(
    caplog, chosen, intercepted, swaps, closed
):
    flow = tflow.tflow()
    addon = addon_for(flow, swaps=swaps)
    nextlayer = next_layer_for(flow, chosen, intercepted)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        addon.next_layer(nextlayer)
    assert isinstance(nextlayer.layer, ClosingLayer) is closed
    assert audit(caplog) == ([("refused-connection", "not-http")] if closed else [])


@pytest.mark.parametrize("swaps, refused", [(True, True), (False, False)])
async def test_an_upgrade_that_is_not_a_websocket_is_refused(caplog, swaps, refused):
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    flow.live = True
    flow.response.status_code = 101
    flow.response.headers["upgrade"] = "something-else"
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon_for(flow, swaps=swaps).response(flow)
    assert (flow.error is not None) is refused
    expected = [("refused-response", "unscrubbable-upgrade")] if refused else []
    assert audit(caplog) == expected


async def test_a_websocket_upgrade_is_not_refused():
    flow = websocket_flow("hello", from_client=False)
    assert flow.response is not None
    flow.live = True
    await addon_for(flow).response(flow)
    assert flow.error is None


# ------------------------------------------------------------ content hosts

CONTENT_HOST = "objects.githubusercontent.com"


class ContentHostSource(Source):
    """The backend's table with a content host: opened and scrubbed like a
    bound host, while the credential it returns may go only to *HOST*."""

    async def bound_names(self, host):
        return {"github"} if host in (HOST, CONTENT_HOST) else set()


async def test_a_content_host_is_scrubbed_and_never_sent_the_value(caplog):
    flow = tflow.tflow(resp=True)
    assert flow.response is not None
    addon = addon_for(flow, source=ContentHostSource())
    flow.request.host = flow.server_conn.sni = CONTENT_HOST
    flow.request.headers["host"] = CONTENT_HOST
    flow.request.headers["authorization"] = "token hsurr:github"
    flow.response.headers["content-type"] = "text/plain"
    flow.response.text = f"stored earlier: {TOKEN}"
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        await addon.request(flow)
        await addon.responseheaders(flow)
        await addon.response(flow)
    assert flow.request.headers["authorization"] == "token hsurr:github"
    assert flow.response.text == "stored earlier: hsurr:github"
    assert audit(caplog) == [("refused", "hsurr:github"), ("scrubbed", None)]


# ------------------------------------------------------------ quotas


class Quota:
    """Answers every count with *verdict* and remembers who was counted."""

    def __init__(self, verdict: QuotaVerdict):
        self.verdict = verdict
        self.taken: list[tuple[str, str | None]] = []

    async def take(self, owner_label, user_id):
        self.taken.append((owner_label, user_id))
        return self.verdict


OVER = QuotaVerdict(
    reason="quota-exceeded", scope="box", limit=1000, window=3600, retry_after=42
)


async def test_a_credentialed_request_within_quota_is_counted_and_sent(caplog):
    flow = tflow.tflow()
    quota = Quota(QuotaVerdict())
    addon = addon_for(flow, quota=quota)
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        await addon.request(flow)
    assert flow.request.headers["authorization"] == f"Bearer {TOKEN}"
    assert flow.response is None
    assert quota.taken == [("session:s-a", "user-a")]
    assert audit(caplog) == [("swapped", "hsurr:github")]


async def test_a_request_with_nothing_swapped_is_not_counted():
    flow = tflow.tflow()
    quota = Quota(OVER)
    addon = addon_for(flow, quota=quota)
    await addon.requestheaders(flow)
    await addon.request(flow)
    assert quota.taken == [] and flow.response is None


@pytest.mark.parametrize(
    "verdict, status",
    [(OVER, 429), (QuotaVerdict(reason="quota-unavailable"), 503)],
    ids=["exceeded", "unavailable"],
)
async def test_past_the_quota_the_box_is_answered_and_nothing_is_sent(
    caplog, verdict, status
):
    flow = tflow.tflow()
    addon = addon_for(flow, quota=Quota(verdict))
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        await addon.request(flow)
    # An answer set in ``request`` is what mitmproxy sends instead of the
    # request itself.
    assert flow.response is not None
    assert flow.response.status_code == status
    assert "request not sent" in (flow.response.text or "")
    if status == 429:
        assert flow.response.headers["retry-after"] == "42"
    # Audited once, as refused, and never as swapped.
    assert audit(caplog) == [("refused-request", verdict.reason)]
    assert TOKEN not in caplog.text


@pytest.mark.parametrize("which", ["down", "bindings_down"])
async def test_the_quota_answer_reaches_the_box_when_the_backend_is_down(caplog, which):
    """The answer is the proxy's own text and carries no value, so a backend
    that cannot vouch for a scrub must not turn it into a dropped connection."""
    source = Source()
    flow = tflow.tflow()
    addon = addon_for(flow, source=source, quota=Quota(OVER))
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        await addon.request(flow)
        setattr(source, which, True)
        # mitmproxy fires both hooks for an answer the addon set itself.
        await addon.responseheaders(flow)
        await addon.response(flow)
    assert flow.error is None
    assert flow.response is not None and flow.response.status_code == 429
    assert audit(caplog) == [("refused-request", "quota-exceeded")]


def h2_get(flow: http.HTTPFlow) -> None:
    """An HTTP/2 GET as ``gh`` or curl sends it: no length, no body."""
    flow.request.http_version = "HTTP/2.0"
    flow.request.headers.pop("content-length", None)
    flow.request.headers["authorization"] = "Bearer hsurr:github"
    flow.request.raw_content = None


async def test_past_the_quota_an_http2_get_is_answered_not_reset(caplog):
    """No length, so ``requestheaders`` swaps its head; it has no body to
    stream, so ``request`` still fires and answers it with the 429."""
    flow = tflow.tflow()
    flow.live = True
    quota = Quota(OVER)
    addon = addon_for(flow, quota=quota)
    h2_get(flow)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
        # Nothing with a value in it, whatever happens next.
        assert flow.request.headers["authorization"] == "Bearer hsurr:github"
        flow.request.raw_content = b""  # the end of the (empty) body
        await addon.request(flow)
    assert flow.error is None
    assert flow.response is not None and flow.response.status_code == 429
    assert flow.response.headers["retry-after"] == "42"
    assert "Do not retry in a loop" in (flow.response.text or "")
    assert quota.taken == [("session:s-a", "user-a")]  # counted once
    assert audit(caplog) == [("refused-request", "quota-exceeded")]


async def test_past_the_quota_a_streaming_body_goes_out_with_no_value(caplog):
    """A body that does stream cannot be answered; its head goes out with the
    placeholder it came with, and the provider refuses it."""
    flow = tflow.tflow()
    addon = addon_for(flow, quota=Quota(OVER))
    h2_get(flow)
    with caplog.at_level(logging.INFO, logger="swap_proxy.audit"):
        await addon.requestheaders(flow)
    flow.request.stream = True  # mitmproxy found the body too large to hold
    await addon.request(flow)
    assert flow.request.headers["authorization"] == "Bearer hsurr:github"
    assert flow.response is None and flow.error is None
    assert audit(caplog) == [("refused-request", "quota-exceeded")]


async def test_a_request_counted_in_requestheaders_is_not_counted_again():
    flow = tflow.tflow()
    quota = Quota(QuotaVerdict())
    addon = addon_for(flow, quota=quota)
    h2_get(flow)
    await addon.requestheaders(flow)
    flow.request.raw_content = b""
    await addon.request(flow)
    assert flow.request.headers["authorization"] == f"Bearer {TOKEN}"
    assert quota.taken == [("session:s-a", "user-a")]
