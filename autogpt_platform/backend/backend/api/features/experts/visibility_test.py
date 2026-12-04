"""Who sees a roster template: staff see drafts, a flag's cohort its experts."""

from unittest.mock import AsyncMock

import pytest

from backend.api.features.experts import visibility
from backend.api.features.experts.models import Expert
from backend.util.feature_flag import Flag

STAFF = Flag.EXPERT_DRAFTS.value


def _template(
    template_id: str, *, is_draft: bool = False, access_flag: str | None = None
) -> Expert:
    return Expert.model_construct(
        id=template_id, is_draft=is_draft, access_flag=access_flag
    )


@pytest.fixture
def flags_on() -> set[str]:
    return set()


@pytest.fixture
def flag_reads(mocker, flags_on: set[str]) -> AsyncMock:
    return mocker.patch.object(
        visibility,
        "is_flag_key_enabled",
        AsyncMock(side_effect=lambda key, user_id: key in flags_on),
    )


async def test_an_ungated_roster_reads_no_flag(flag_reads: AsyncMock):
    roster = [_template("maria"), _template("max")]

    assert await visibility.visible_templates(roster, "user-1") == roster
    flag_reads.assert_not_awaited()


async def test_a_signed_out_caller_sees_no_hidden_template(
    flag_reads: AsyncMock, flags_on: set[str]
):
    flags_on.update({STAFF, "beta"})
    roster = [
        _template("maria"),
        _template("draft", is_draft=True),
        _template("cohort", access_flag="beta"),
    ]

    shown = await visibility.visible_templates(roster, None)

    assert [t.id for t in shown] == ["maria"]
    flag_reads.assert_not_awaited()


@pytest.mark.parametrize(
    "is_draft, access_flag, on, shown",
    [
        (True, None, set(), False),
        (True, None, {STAFF}, True),
        (False, "beta", set(), False),
        (False, "beta", {"beta"}, True),
        (True, "beta", {STAFF}, False),
        (True, "beta", {"beta"}, False),
        (True, "beta", {STAFF, "beta"}, True),
    ],
)
async def test_a_template_shows_only_when_every_gate_is_open(
    flag_reads: AsyncMock,
    flags_on: set[str],
    is_draft: bool,
    access_flag: str | None,
    on: set[str],
    shown: bool,
):
    flags_on.update(on)

    assert await visibility.template_visible(is_draft, access_flag, "user-1") is shown


async def test_each_flag_is_read_once_for_the_user(
    flag_reads: AsyncMock, flags_on: set[str]
):
    flags_on.update({STAFF, "beta"})
    roster = [
        _template("draft-1", is_draft=True),
        _template("draft-2", is_draft=True),
        _template("beta-1", access_flag="beta"),
        _template("beta-2", access_flag="beta"),
        _template("gamma", access_flag="gamma"),
    ]

    shown = await visibility.visible_templates(roster, "user-1")

    assert [t.id for t in shown] == ["draft-1", "draft-2", "beta-1", "beta-2"]
    assert sorted(call.args for call in flag_reads.await_args_list) == [
        ("beta", "user-1"),
        (STAFF, "user-1"),
        ("gamma", "user-1"),
    ]
