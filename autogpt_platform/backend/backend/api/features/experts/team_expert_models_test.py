import pytest

from backend.api.features.experts.models import Expert
from backend.api.features.experts.team_expert_models import (
    TeamExpert,
    TeamExpertPermissions,
)
from backend.data.expert_access import ExpertAccess, TeamExpertStanding

# What a private expert's answer has and a team's doesn't, so a field added to
# one is decided for the other.
_LEFT_OUT = {
    # A template's, or a voice saved with samples, which a team's has none of.
    "voice_samples",
    "day_one",
    "protected_soul_rules",
    "is_template",
    "is_draft",
    "access_flag",
    # Never answered for an archived one.
    "is_archived",
    # In `budgets`, which not everyone sees.
    "weekly_budget",
    "daily_budget",
    "five_hour_budget",
    # Named `paused_at`.
    "schedules_paused_at",
    # In `connected_providers`, and one at a time from its own route.
    "credential_count",
    "credential_providers",
    # What a team's expert can't do yet.
    "skills",
    "last_run_at",
    "last_run_status",
    "weekly_spend",
    "daily_spend",
    "daily_resets_at",
    "five_hour_spend",
    "five_hour_resets_at",
    "learning_paused_at",
    # A person's own grouping.
    "pod_id",
}
_ITS_OWN = {
    "budgets",
    "connected_providers",
    "created_at",
    "created_by_user_id",
    # A person is responsible for the routines of an expert of their own.
    "needs_someone_responsible",
    "pause",
    "paused_at",
    # A person's own is changed by that person alone.
    "soul_version",
}


def test_a_field_of_a_private_expert_is_a_teams_too_or_left_out_on_purpose():
    private, teams = set(Expert.model_fields), set(TeamExpert.model_fields)
    assert private - teams == _LEFT_OUT
    assert teams - private == _ITS_OWN


@pytest.mark.parametrize(
    "access, named",
    [
        (ExpertAccess.TEAM_ADMIN, "team_admin"),
        (ExpertAccess.TEAM_MEMBER, "team_member"),
        (ExpertAccess.VIEW, "view"),
    ],
)
def test_permissions_name_each_standing_in_a_team(access: ExpertAccess, named: str):
    assert TeamExpertPermissions.of(_standing(access)).access == named


def test_permissions_refuse_a_standing_no_team_gives():
    with pytest.raises(ValueError):
        TeamExpertPermissions.of(_standing(ExpertAccess.OWNER))


def _standing(access: ExpertAccess) -> TeamExpertStanding:
    return TeamExpertStanding(
        organization_id="org",
        team_id="team",
        access=access,
        may_manage=False,
        may_stop=False,
    )
