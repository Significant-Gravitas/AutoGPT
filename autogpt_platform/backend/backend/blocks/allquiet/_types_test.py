"""Unit tests for the All Quiet response models."""

import pytest
from pydantic import ValidationError

from backend.blocks.allquiet._types import Incident, OnCallShift, Team


class TestNullableResponseFields:
    """The API documents these fields as nullable; an explicit null must
    fall back to the default instead of failing the whole response."""

    def test_incident_with_null_fields_validates(self):
        incident = Incident.model_validate(
            {
                "id": "incident-1",
                "title": None,
                "createdAt": None,
                "attributes": None,
                "services": None,
                "teams": None,
                "allowedIntents": None,
                "onCallUsers": [
                    {
                        "id": "user-1",
                        "displayName": None,
                        "avatarUrl": None,
                        "email": None,
                    }
                ],
                "integration": {"id": "int-1", "displayName": None},
            }
        )

        assert incident.title == ""
        assert incident.created_at == ""
        assert incident.attributes == []
        assert incident.services == []
        assert incident.teams == []
        assert incident.allowed_intents == []
        (user,) = incident.on_call_users
        assert user.display_name == ""
        assert user.avatar_url == ""
        assert user.email == ""
        assert incident.integration is not None
        assert incident.integration.display_name == ""
        # Genuinely optional fields keep None.
        assert incident.status is None
        assert incident.severity is None

    def test_null_on_call_users_and_attribute_fields(self):
        incident = Incident.model_validate(
            {
                "id": "incident-2",
                "onCallUsers": None,
                "attributes": [{"name": None, "value": None}],
            }
        )

        assert incident.on_call_users == []
        (attribute,) = incident.attributes
        assert attribute.name == ""
        assert attribute.value == ""

    def test_null_team_and_on_call_fields(self):
        team = Team.model_validate(
            {"id": "team-1", "displayName": None, "timeZoneId": None, "labels": None}
        )
        shift = OnCallShift.model_validate(
            {"user": None, "team": {"id": "team-1"}, "availabilities": None}
        )

        assert (team.display_name, team.time_zone_id, team.labels) == ("", "", [])
        assert (shift.user, shift.availabilities) == (None, [])

    def test_a_value_of_the_wrong_type_is_still_refused(self):
        with pytest.raises(ValidationError, match="title"):
            Incident.model_validate({"id": "incident-3", "title": 123})
