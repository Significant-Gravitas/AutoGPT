"""The fake PostHog against the backend's own client (posthog-python), pointed
at a running scripted model as POSTHOG_HOST: it keeps what the client sends, in
order, answers the client's flag reads with the flags a journey set for that
person (none unless it set some), and shows one person's events. The last
tests call ``FakePostHog.handle`` for what the client never sends."""

import gzip
import json
import urllib.parse
import urllib.request
from http import HTTPStatus

import pytest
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


def set_flags(url: str, distinct_id: str, flags: dict) -> dict:
    query = urllib.parse.urlencode({"distinct_id": distinct_id})
    request = urllib.request.Request(
        f"{url}/__posthog__/flags?{query}",
        data=json.dumps(flags).encode(),
        headers={"Content-Type": "application/json"},
        method="PUT",
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def test_a_flag_set_for_a_person_is_served_to_them_alone(scripted_model):
    set_flags(scripted_model.url, "user-1", {"expert-tasks": True})
    client = Posthog(KEY, host=scripted_model.url)
    try:
        mine = client.get_feature_flag_result("expert-tasks", "user-1")
        theirs = client.get_feature_flag_result("expert-tasks", "user-2")
        unset = client.get_feature_flag_result("chat-mode-option", "user-1")
    finally:
        client.shutdown()

    assert mine is not None
    assert (mine.enabled, mine.variant, mine.get_value()) == (True, None, True)
    assert theirs is None
    assert unset is None


def test_a_variant_a_false_and_a_payload_answer_as_posthog_serves_them(
    scripted_model,
):
    set_flags(
        scripted_model.url,
        "user-1",
        {
            "copilot-auto-mode": "enforce",
            "chat-mode-option": False,
            "copilot-bot-platforms": ["discord"],
        },
    )
    client = Posthog(KEY, host=scripted_model.url)
    try:
        variant = client.get_feature_flag_result("copilot-auto-mode", "user-1")
        off = client.get_feature_flag_result("chat-mode-option", "user-1")
        payload = client.get_feature_flag_result("copilot-bot-platforms", "user-1")
    finally:
        client.shutdown()

    assert variant is not None and off is not None and payload is not None
    assert (variant.enabled, variant.get_value()) == (True, "enforce")
    assert (off.enabled, off.get_value()) == (False, False)
    assert (payload.enabled, payload.payload) == (True, ["discord"])


def test_setting_a_persons_flags_replaces_what_was_set_and_can_be_read_back():
    fake = FakePostHog()
    put = json.dumps({"expert-tasks": True, "copilot-auto-mode": True}).encode()
    fake.handle("PUT", "/__posthog__/flags", "distinct_id=u", put, {})
    status, answer = fake.handle(
        "PUT", "/__posthog__/flags", "distinct_id=u", b'{"expert-tasks": true}', {}
    )

    read, flags = fake.handle("GET", "/__posthog__/flags", "distinct_id=u", b"", {})

    assert (status, answer) == (HTTPStatus.OK, {"flags": {"expert-tasks": True}})
    assert (read, flags) == (HTTPStatus.OK, {"flags": {"expert-tasks": True}})


def test_a_flag_read_answers_only_the_flags_it_asks_for():
    fake = FakePostHog()
    put = json.dumps({"expert-tasks": True, "copilot-auto-mode": True}).encode()
    fake.handle("PUT", "/__posthog__/flags", "distinct_id=u", put, {})
    asked = {"distinct_id": "u", "flag_keys_to_evaluate": ["expert-tasks"]}

    status, answer = fake.handle(
        "POST", "/flags/", "v=2", json.dumps(asked).encode(), {}
    )

    assert status == HTTPStatus.OK
    assert list(answer["flags"]) == ["expert-tasks"]


@pytest.mark.parametrize(
    "query, body",
    [
        ("", b'{"expert-tasks": true}'),
        ("distinct_id=u", b'["expert-tasks"]'),
        ("distinct_id=u", b'{"expert-tasks": 1}'),
        ("distinct_id=u", b'{"expert-tasks": null}'),
    ],
)
def test_flags_without_a_person_or_of_no_flag_shape_are_refused(query, body):
    fake = FakePostHog()

    status, _ = fake.handle("PUT", "/__posthog__/flags", query, body, {})

    assert status == HTTPStatus.BAD_REQUEST
    assert fake.handle("GET", "/__posthog__/flags", "distinct_id=u", b"", {})[1] == {
        "flags": {}
    }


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
