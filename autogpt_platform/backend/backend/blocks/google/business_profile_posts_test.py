"""Posts and photos: what each sends Google."""

import base64

import pytest

from backend.blocks.google import business_profile_photos
from backend.blocks.google._business_profile_api import UPLOAD_API, V4_API
from backend.blocks.google.business_profile_photos import (
    GoogleBusinessProfileAddPhotoBlock,
)
from backend.blocks.google.business_profile_posts import (
    GoogleBusinessProfileCreatePostBlock,
)
from backend.blocks.google.conftest import FakeGoogle
from backend.util.exceptions import BlockInputError

_LOCATION = "accounts/1/locations/7"
_POSTS = f"{V4_API}/{_LOCATION}/localPosts"
_MEDIA = f"{V4_API}/{_LOCATION}/media"


async def test_an_event_post_carries_its_schedule_and_button(
    fake_google: FakeGoogle, run
):
    fake_google.routes[("POST", _POSTS)] = {
        "name": f"{_LOCATION}/localPosts/1",
        "state": "LIVE",
    }
    outputs = await run(
        GoogleBusinessProfileCreatePostBlock(),
        location=_LOCATION,
        text="Bread-making class, all welcome.",
        post_type="event",
        title="Bread class",
        starts_at="2026-12-20T10:00",
        ends_at="2026-12-20",
        button="book",
        button_url="https://cornerbakery.example/class",
        image_url="https://cornerbakery.example/class.jpg",
    )
    assert fake_google.sent("POST", _POSTS)[0]["body"] == {
        "summary": "Bread-making class, all welcome.",
        "topicType": "EVENT",
        "callToAction": {
            "actionType": "BOOK",
            "url": "https://cornerbakery.example/class",
        },
        "media": [
            {
                "mediaFormat": "PHOTO",
                "sourceUrl": "https://cornerbakery.example/class.jpg",
            }
        ],
        "event": {
            "title": "Bread class",
            "schedule": {
                "startDate": {"year": 2026, "month": 12, "day": 20},
                "startTime": {"hours": 10, "minutes": 0},
                "endDate": {"year": 2026, "month": 12, "day": 20},
                "endTime": {"hours": 23, "minutes": 59},
            },
        },
    }
    assert outputs["post"][0].state == "LIVE"


async def test_an_offer_has_no_button_and_keeps_its_coupon(
    fake_google: FakeGoogle, run
):
    fake_google.routes[("POST", _POSTS)] = {"name": f"{_LOCATION}/localPosts/2"}
    await run(
        GoogleBusinessProfileCreatePostBlock(),
        location=_LOCATION,
        text="10% off loaves this week.",
        post_type="offer",
        title="Loaf week",
        starts_at="2026-12-15",
        ends_at="2026-12-21",
        button="call",
        coupon_code="LOAF10",
    )
    body = fake_google.sent("POST", _POSTS)[0]["body"]
    assert "callToAction" not in body
    assert (body["topicType"], body["offer"]) == ("OFFER", {"couponCode": "LOAF10"})


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"button": "order"}, "Give the link the order button opens"),
        ({"image_url": "workspace://abc"}, "must be a public link"),
        ({"post_type": "event", "title": "Class"}, "needs a title, a start and an end"),
        (
            {
                "post_type": "event",
                "title": "Class",
                "starts_at": "2026-12-20",
                "ends_at": "2026-12-19",
            },
            "end must come after the start",
        ),
        (
            {
                "post_type": "offer",
                "title": "Sale",
                "starts_at": "soon",
                "ends_at": "2026-12-19",
            },
            "isn't a date or time",
        ),
        (
            {
                "post_type": "event",
                "title": "Class",
                "starts_at": "2026-12-20T10:00:01",
                "ends_at": "2026-12-20T10:00:59",
            },
            "end must come after the start",
        ),
    ],
)
async def test_refuses_posts_google_would_not_take(
    fake_google: FakeGoogle, run, fields: dict, message: str
):
    with pytest.raises(BlockInputError, match=message):
        await run(
            GoogleBusinessProfileCreatePostBlock(),
            location=_LOCATION,
            text="Hello",
            **fields,
        )
    assert fake_google.calls == []


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> None:
    """The file store hands back a data URI as it is."""

    async def store(file, execution_context, *, return_format):
        return file

    monkeypatch.setattr(business_profile_photos, "store_media_file", store)


async def test_uploads_a_photo_then_adds_it(fake_google: FakeGoogle, run, stored):
    jpeg = b"\xff\xd8\xff\xe0 photo bytes"
    fake_google.routes[("POST", f"{_MEDIA}:startUpload")] = {"resourceName": "slot-1"}
    fake_google.routes[("POST", f"{UPLOAD_API}/slot-1")] = {}
    fake_google.routes[("POST", _MEDIA)] = {
        "name": f"{_LOCATION}/media/p1",
        "googleUrl": "https://lh3.googleusercontent.com/p1",
        "locationAssociation": {"category": "INTERIOR"},
    }
    outputs = await run(
        GoogleBusinessProfileAddPhotoBlock(),
        location=_LOCATION,
        photo=f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}",
        category="INTERIOR",
        description="The new counter",
    )
    [upload] = fake_google.sent("POST", f"{UPLOAD_API}/slot-1")
    assert (upload["data"], upload["content_type"], upload["params"]) == (
        jpeg,
        "image/jpeg",
        {"upload_type": "media"},
    )
    assert fake_google.sent("POST", _MEDIA)[0]["body"] == {
        "mediaFormat": "PHOTO",
        "locationAssociation": {"category": "INTERIOR"},
        "dataRef": {"resourceName": "slot-1"},
        "description": "The new counter",
    }
    assert outputs["photo"][0].url == "https://lh3.googleusercontent.com/p1"


@pytest.mark.parametrize(
    "declared, data, sent_as",
    [
        ("application/octet-stream", b"\xff\xd8\xff\xe0 jpeg bytes", "image/jpeg"),
        ("image/jpeg", b"\x89PNG\r\n\x1a\n png bytes", "image/png"),
    ],
)
async def test_reads_the_photo_type_from_the_file_itself(
    fake_google: FakeGoogle, run, stored, declared: str, data: bytes, sent_as: str
):
    # A photo served as /download.bin comes back as application/octet-stream.
    fake_google.routes[("POST", f"{_MEDIA}:startUpload")] = {"resourceName": "slot-2"}
    fake_google.routes[("POST", f"{UPLOAD_API}/slot-2")] = {}
    fake_google.routes[("POST", _MEDIA)] = {"name": f"{_LOCATION}/media/p2"}
    await run(
        GoogleBusinessProfileAddPhotoBlock(),
        location=_LOCATION,
        photo=f"data:{declared};base64,{base64.b64encode(data).decode()}",
    )
    [upload] = fake_google.sent("POST", f"{UPLOAD_API}/slot-2")
    assert (upload["data"], upload["content_type"]) == (data, sent_as)


async def test_refuses_a_file_that_isnt_a_photo(fake_google: FakeGoogle, run, stored):
    with pytest.raises(BlockInputError, match="JPG and PNG photos only"):
        await run(
            GoogleBusinessProfileAddPhotoBlock(),
            location=_LOCATION,
            photo="data:text/plain;base64,aGVsbG8=",
        )
    assert fake_google.calls == []
