"""Tests for All Quiet response models' handling of documented nullable fields."""

import pytest
from pydantic import ValidationError

from backend.blocks.allquiet._types import (
    AllQuietEntity,
    AllQuietUser,
    Incident,
    IncidentAttribute,
)


@pytest.mark.parametrize(
    ("alias", "attr", "expected"),
    [
        ("title", "title", ""),
        ("createdAt", "created_at", ""),
        ("attributes", "attributes", []),
        ("services", "services", []),
        ("onCallUsers", "on_call_users", []),
        ("teams", "teams", []),
        ("allowedIntents", "allowed_intents", []),
    ],
)
def test_incident_nullable_field_falls_back_to_default(
    alias: str, attr: str, expected: object
):
    """The Public API marks these fields nullable; one null must not fail the page."""
    incident = Incident.model_validate({"id": "inc-1", alias: None})
    assert getattr(incident, attr) == expected


@pytest.mark.parametrize(
    ("model", "payload", "attr"),
    [
        (AllQuietEntity, {"displayName": None}, "display_name"),
        (AllQuietUser, {"displayName": None}, "display_name"),
        (AllQuietUser, {"email": None}, "email"),
        (AllQuietUser, {"avatarUrl": None}, "avatar_url"),
        (IncidentAttribute, {"name": None}, "name"),
        (IncidentAttribute, {"value": None}, "value"),
    ],
)
def test_nested_nullable_field_falls_back_to_empty_string(
    model: type, payload: dict, attr: str
):
    assert getattr(model.model_validate(payload), attr) == ""


def test_real_shaped_incident_with_nulls():
    """A single null field (e.g. an on-call user without an avatar) must not
    hide the rest of the page."""
    payload = {
        "id": "inc-1",
        "title": "Storefront down",
        "createdAt": None,
        "teams": None,
        "services": None,
        "attributes": [{"name": "host", "value": None}],
        "allowedIntents": None,
        "integration": {"id": "int-1", "displayName": None},
        "onCallUsers": [
            {
                "id": "user-1",
                "displayName": "Ngozi",
                "avatarUrl": "https://cdn.allquiet.app/avatars/x.png",
                "email": "ngozi@example.com",
            },
            {
                "id": "user-2",
                "displayName": "Tomas",
                "avatarUrl": None,
                "email": None,
            },
        ],
        "hasMore": False,
    }

    incident = Incident.model_validate(payload)

    assert incident.title == "Storefront down"
    assert incident.created_at == ""
    assert incident.teams == []
    assert incident.services == []
    assert incident.allowed_intents == []
    assert incident.attributes[0].name == "host"
    assert incident.attributes[0].value == ""
    assert incident.integration is not None
    assert incident.integration.display_name == ""
    assert len(incident.on_call_users) == 2
    assert incident.on_call_users[0].avatar_url == (
        "https://cdn.allquiet.app/avatars/x.png"
    )
    assert incident.on_call_users[1].avatar_url == ""
    assert incident.on_call_users[1].email == ""


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (Incident, {"id": "inc-1", "title": 123}),
        (Incident, {"id": "inc-1", "teams": "not-a-list"}),
        (AllQuietUser, {"avatarUrl": {"url": "https://example.com/a.png"}}),
    ],
)
def test_non_null_wrong_type_still_rejected(model: type, payload: dict):
    """Before-validators only coerce None; Pydantic enforces all other types."""
    with pytest.raises(ValidationError):
        model.model_validate(payload)
