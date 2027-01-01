import pytest
from aiohttp import ClientConnectionError

from backend.blocks.shipstation._api import ShipStationAPI
from backend.blocks.shipstation._fake_shipstation_test import (
    LIVE_KEY,
    credentials,
    fake_shipstation,
    page,
    refusal,
    reply,
    run,
)
from backend.blocks.shipstation.labels import ShipStationListLabelsBlock
from backend.blocks.shipstation.void_label import ShipStationVoidLabelBlock
from backend.util.exceptions import BlockExecutionError
from backend.util.request import HTTPServerError, ResponseTooLargeError

LABELS = "GET /labels"
VOID = "PUT /labels/se-1/void"
BUSY = reply({"message": "slow down"}, 429, Retry_After="7")


async def test_the_key_goes_only_in_its_header():
    with fake_shipstation() as fake:
        fake.on(LABELS, page("labels", []))
        await run(ShipStationListLabelsBlock(), key=f" {LIVE_KEY}\n")
    call = fake.sent(LABELS)[0]
    assert call["headers"]["API-Key"] == LIVE_KEY
    assert LIVE_KEY not in str({**call, "headers": ""})


@pytest.mark.parametrize(
    ("answer", "says"),
    [
        (refusal("unauthorized", LIVE_KEY, 401), "does not accept this API key"),
        (reply(b"Unauthorized", 401), "does not accept this API key"),
        (reply(b"", 402), "Standard or Premium"),
        (refusal("unspecified", "Pay up", 402), "Premium.*ShipStation says: Pay up"),
        (refusal("invalid_billing_plan", "x", 400), "Standard or Premium"),
        (refusal("trial_expired", "x", 403), "Standard or Premium"),
        (refusal("insufficient_funds", "x", 402), "balance this carrier charges"),
        (refusal("forbidden", "x", 403), "plan may not include it"),
        (reply(b"", 404), "no such record"),
        (refusal("unspecified", "carrier_id se-9 not found", 404), "se-9 not found"),
        (
            refusal("unspecified", "Invalid\n service_code", 400),
            "Invalid service_code",
        ),
        (reply(b"<html>secret page</html>", 400), "HTTP 400"),
        (reply(b"", 302), "HTTP 302"),
    ],
)
async def test_a_refusal_is_put_in_the_shop_owners_words(answer, says):
    with fake_shipstation() as fake:
        fake.on(LABELS, answer)
        with pytest.raises(BlockExecutionError, match=says) as caught:
            await run(ShipStationListLabelsBlock())
    assert len(fake.calls) == 1
    assert LIVE_KEY not in str(caught.value)
    assert "secret page" not in str(caught.value)


async def test_a_refused_key_asks_for_a_new_connection():
    with fake_shipstation() as fake:
        fake.on(LABELS, refusal("unauthorized", status=401))
        with pytest.raises(BlockExecutionError) as caught:
            await run(ShipStationListLabelsBlock())
    assert getattr(caught.value.__cause__, "status_code", None) == 401


@pytest.mark.parametrize("key", ["", "two words", "clé"])
async def test_text_that_cannot_be_a_key_is_never_sent(key):
    with fake_shipstation() as fake:
        with pytest.raises(BlockExecutionError, match="does not accept this API key"):
            await run(ShipStationListLabelsBlock(), key=key)
    assert fake.calls == []


async def test_a_read_waits_as_long_as_shipstation_asks():
    with fake_shipstation() as fake:
        fake.on(LABELS, BUSY, page("labels", []))
        await run(ShipStationListLabelsBlock())
    (wait,) = fake.sleep.await_args.args
    assert 7 <= wait < 8


async def test_a_read_does_not_wait_for_many_minutes():
    with fake_shipstation() as fake:
        fake.on(LABELS, reply({}, 429, Retry_After="3600"))
        with pytest.raises(BlockExecutionError, match="limiting requests"):
            await run(ShipStationListLabelsBlock())
    fake.sleep.assert_not_awaited()


@pytest.mark.parametrize("trouble", [ClientConnectionError(), TimeoutError()])
async def test_a_read_is_tried_again_after_no_answer(trouble):
    with fake_shipstation() as fake:
        fake.on(LABELS, trouble, reply(b"", 503), page("labels", []))
        assert (await run(ShipStationListLabelsBlock()))["labels"] == []
    assert len(fake.calls) == 3


async def test_a_read_that_keeps_failing_is_the_vendors_fault():
    with fake_shipstation() as fake:
        fake.on(LABELS, reply(b"", 500))
        with pytest.raises(HTTPServerError, match="HTTP 500"):
            await ShipStationAPI(credentials()).get(dict, "/v2/labels")
    assert len(fake.calls) == 3


@pytest.mark.parametrize(
    "answer",
    [
        reply(b"", 500),
        reply(b"", 408),
        reply(b"not json"),
        TimeoutError(),
        ClientConnectionError(),
        ResponseTooLargeError(1),
    ],
)
async def test_a_change_with_no_clear_answer_is_not_repeated(answer):
    with fake_shipstation() as fake:
        fake.on(VOID, answer)
        with pytest.raises(Exception, match="may have been voided.*before trying"):
            await run(ShipStationVoidLabelBlock(), label_id="se-1")
    assert fake.routes == [VOID]


async def test_a_change_that_was_turned_away_is_not_repeated_either():
    with fake_shipstation() as fake:
        fake.on(VOID, BUSY)
        with pytest.raises(BlockExecutionError, match="limiting requests"):
            await run(ShipStationVoidLabelBlock(), label_id="se-1")
    assert fake.routes == [VOID]
    fake.sleep.assert_not_awaited()


@pytest.mark.parametrize("bad", ["", "../carriers", "se-1/void", "1234", "se-1?a=b"])
async def test_only_an_id_goes_into_an_address(bad):
    with fake_shipstation() as fake:
        with pytest.raises(BlockExecutionError, match="not a ShipStation label ID"):
            await run(ShipStationVoidLabelBlock(), label_id=bad)
    assert fake.calls == []
