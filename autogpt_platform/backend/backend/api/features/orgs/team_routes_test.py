"""A workspace request's join policy is checked before any database call."""

import pytest
from pydantic import ValidationError

from backend.api.features.orgs.team_model import CreateTeamRequest, UpdateTeamRequest


@pytest.mark.parametrize("request_model", [CreateTeamRequest, UpdateTeamRequest])
def test_a_request_refuses_an_unknown_join_policy(request_model):
    with pytest.raises(ValidationError, match="join_policy"):
        request_model(name="Dev", join_policy="SECRET")
