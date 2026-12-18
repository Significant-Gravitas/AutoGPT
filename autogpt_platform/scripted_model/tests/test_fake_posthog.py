"""The fake PostHog against the backend's own client (posthog-python), pointed
at a running scripted model as POSTHOG_HOST: it keeps what the client sends, in
order, answers the client's flag reads with no flags, and shows one person's
events. The last tests call ``FakePostHog.handle`` for what the client never
sends."""

import gzip
import json
import urllib.parse
import urllib.request
from http import HTTPStatus

from posthog import Posthog
from scripted_model.fake_posthog import FakePostHog

KEY = "phc_journeys_fake_posthog"  # pragma: allowlist secret


def inbox(url: str, distinct_id: str) -> list[dict]:
    query = urllib.parse.urlencode({"distinct_id": distinct_id})
    with urllib.request.urlopen(f"{url}/__posthog__/events?{query}") as response:
        return json.load(response)["events"]


def test_the_clients_events_are_kept_in_the_order_received(scripted_model):
    client = Posthog(KEY, host=scripted_model.url, sync_mode=True)
    try:
        client.capture(
            distinct_id="user-1",
            event="signup_completed",
            properties={"$set": {"marketing_consent": True}},
        )
        client.capture(distinct_id="user-2", event="trial_started")
        client.capture(
            distinct_id="user-1",
            event="$set",
            properties={"$set": {"marketing_consent": False}},
        )
    finally:
        client.shutdown()

    events = inbox(scripted_model.url, "user-1")
    assert [(e["event"], e["properties"]["$set"]) for e in events] == [
        ("signup_completed", {"marketing_consent": True}),
        ("$set", {"marketing_consent": False}),
    ]
    assert [e["event"] for e in inbox(scripted_model.url, "user-2")] == [
        "trial_started"
    ]


def test_a_flag_read_finds_no_flag_and_falls_back(scripted_model):
    client = Posthog(KEY, host=scripted_model.url)
    try:
        result = client.get_feature_flag_result("chat-mode-option", "user-1")
    finally:
        client.shutdown()

    assert result is None
    assert scripted_model.journal() == []


def test_a_gzipped_batch_is_read_and_one_without_the_key_refused():
    fake = FakePostHog()
    batch = {"api_key": KEY, "batch": [{"event": "e", "distinct_id": "u"}]}

    status, _ = fake.handle(
        "POST",
        "/batch/",
        "",
        gzip.compress(json.dumps(batch).encode()),
        {"content-encoding": "gzip"},
    )
    refused, _ = fake.handle(
        "POST", "/batch/", "", json.dumps({"batch": batch["batch"]}).encode(), {}
    )

    assert (status, refused) == (HTTPStatus.OK, HTTPStatus.UNAUTHORIZED)
    assert [e["event"] for e in fake.events("u")] == ["e"]


def test_forgetting_a_person_keeps_everyone_elses_events():
    fake = FakePostHog()
    batch = {
        "api_key": KEY,
        "batch": [
            {"event": "a", "distinct_id": "mine"},
            {"event": "b", "distinct_id": "theirs"},
        ],
    }
    fake.handle("POST", "/batch/", "", json.dumps(batch).encode(), {})

    refused, _ = fake.handle("DELETE", "/__posthog__/events", "", b"", {})
    status, answer = fake.handle(
        "DELETE", "/__posthog__/events", "distinct_id=mine", b"", {}
    )

    assert refused == HTTPStatus.BAD_REQUEST
    assert (status, answer) == (HTTPStatus.OK, {"deleted": 1})
    assert [e["event"] for e in fake.events()] == ["b"]
