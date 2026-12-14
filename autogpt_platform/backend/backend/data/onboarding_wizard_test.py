import logging
from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock, Mock

import pytest
from pydantic import ValidationError

from backend.data.model import UserOnboarding
from backend.data.onboarding import (
    UserOnboardingUpdate,
    get_user_onboarding,
    update_user_onboarding,
)
from backend.util.json import SafeJson


def wizard_progress(**changes: Any) -> dict[str, Any]:
    return {
        "version": 1,
        "currentStep": "subscription",
        "completedSteps": ["team", "autopilot", "role", "painPoints", "hire"],
        "role": "Founder",
        "otherRole": "",
        "painPoints": ["Research"],
        "otherPainPoint": "",
        "selectedBilling": "monthly",
        "hasUserSelectedBilling": False,
        "selectedCountryCode": "US",
        "hiredTemplateIds": ["template-1"],
        **changes,
    }


def test_wizard_progress_survives_request_validation():
    payload = wizard_progress()
    update = UserOnboardingUpdate.model_validate(
        {"wizardProgress": payload, "wizardRevision": 0, "wizardUserId": "user-one"}
    )

    assert update.model_dump()["wizardProgress"] == payload


def test_wizard_progress_saves_on_the_sign_in_access_step():
    payload = wizard_progress(
        currentStep="access", completedSteps=["access", "team", "autopilot"]
    )
    update = UserOnboardingUpdate.model_validate(
        {"wizardProgress": payload, "wizardRevision": 0, "wizardUserId": "user-one"}
    )

    assert update.model_dump()["wizardProgress"] == payload


def test_wizard_progress_saves_on_the_connect_tools_step():
    payload = wizard_progress(
        currentStep="connectTools",
        completedSteps=["team", "autopilot", "role", "interview", "subscription"],
    )
    update = UserOnboardingUpdate.model_validate(
        {"wizardProgress": payload, "wizardRevision": 0, "wizardUserId": "user-one"}
    )

    assert update.model_dump()["wizardProgress"] == payload


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 2},
        {"currentStep": "ONBOARDING_COMPLETE"},
        {"completedSteps": ["ONBOARDING_COMPLETE"]},
        {"completedSteps": ["role"] * 10},
        {"role": "a" * 101},
        {"otherRole": "a" * 101},
        {"painPoints": ["a" * 201]},
        {"painPoints": ["\x00"]},
        {"painPoints": ["Research"] * 21},
        {"otherPainPoint": "a" * 2001},
        {"selectedBilling": "weekly"},
        {"selectedCountryCode": "USA"},
        {"selectedCountryCode": "us"},
        {"hasUserSelectedBilling": "false"},
        {"hiredTemplateIds": ["a" * 129]},
        {"hiredTemplateIds": ["\x00"]},
        {"hiredTemplateIds": ["template"] * 101},
        {"userId": "another-user"},
        {"subscriptionTier": "MAX"},
    ],
)
def test_wizard_progress_rejects_malformed_or_authoritative_fields(changes):
    with pytest.raises(ValidationError):
        UserOnboardingUpdate.model_validate(
            {
                "wizardProgress": wizard_progress(**changes),
                "wizardRevision": 0,
                "wizardUserId": "user-one",
            }
        )


@pytest.fixture
def draft_transaction(mocker):
    tx = Mock()
    tx.useronboarding.update_many = AsyncMock(return_value=1)
    tx.useronboarding.find_unique_or_raise = AsyncMock()
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=tx)
    context.__aexit__ = AsyncMock(return_value=False)
    mocker.patch("backend.data.onboarding.transaction", return_value=context)
    return tx


@pytest.mark.asyncio(loop_scope="function")
async def test_saving_draft_scopes_user_and_never_completes_or_rewards(
    mocker, draft_transaction
):
    prisma = mocker.patch("backend.data.onboarding.UserOnboarding.prisma")
    prisma.return_value.upsert = AsyncMock(return_value=Mock(notified=[]))
    reward = mocker.patch("backend.data.onboarding._reward_user", AsyncMock())
    credit = mocker.patch("backend.data.onboarding.get_user_credit_model", AsyncMock())
    notify = mocker.patch(
        "backend.data.onboarding._send_onboarding_notification", AsyncMock()
    )
    completed = mocker.patch("backend.data.onboarding.track_onboarding_completed")
    payload = wizard_progress()

    await update_user_onboarding(
        "authenticated-user",
        UserOnboardingUpdate.model_validate(
            {
                "wizardProgress": payload,
                "wizardRevision": 3,
                "wizardUserId": "authenticated-user",
                "userId": "another-user",
            }
        ),
    )

    calls = prisma.return_value.upsert.call_args_list
    assert all(
        call.kwargs["where"] == {"userId": "authenticated-user"} for call in calls
    )
    assert len(calls) == 1
    draft_transaction.useronboarding.update_many.assert_awaited_once_with(
        where={"userId": "authenticated-user", "OR": [{"wizardRevision": 3}]},
        data={
            "wizardProgress": SafeJson(payload),
            "role": "Other",
            "roleOther": "Founder",
            "wizardRevision": {"increment": 1},
            "wizardWriterId": None,
            "wizardWriteSeq": None,
        },
    )
    draft_transaction.useronboarding.find_unique_or_raise.assert_awaited_once_with(
        where={"userId": "authenticated-user"}
    )
    reward.assert_not_awaited()
    credit.assert_not_awaited()
    notify.assert_not_awaited()
    completed.assert_not_called()


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize(
    "changes, role",
    [
        ({"role": "Marketing"}, {"role": "Marketing", "roleOther": None}),
        ({"currentStep": "role"}, {}),
        ({"currentStep": "autopilot"}, {}),
        ({"role": ""}, {}),
    ],
    ids=["answered", "on-role-step", "back-before-it", "unanswered"],
)
async def test_the_answered_role_is_kept_in_the_drafts_own_write(
    mocker, draft_transaction, changes, role
):
    """In the revision-checked write, so a stale draft that loses the race
    never leaves its role over the newer draft's."""
    prisma = mocker.patch("backend.data.onboarding.UserOnboarding.prisma")
    prisma.return_value.upsert = AsyncMock(return_value=Mock(notified=[]))
    payload = wizard_progress(**changes)

    await update_user_onboarding(
        "user-one",
        UserOnboardingUpdate.model_validate(
            {"wizardProgress": payload, "wizardRevision": 3, "wizardUserId": "user-one"}
        ),
    )

    draft_transaction.useronboarding.update_many.assert_awaited_once_with(
        where={"userId": "user-one", "OR": [{"wizardRevision": 3}]},
        data={
            "wizardProgress": SafeJson(payload),
            **role,
            "wizardRevision": {"increment": 1},
            "wizardWriterId": None,
            "wizardWriteSeq": None,
        },
    )


@pytest.mark.asyncio(loop_scope="function")
async def test_a_named_tab_may_save_over_its_own_later_saves(mocker, draft_transaction):
    prisma = mocker.patch("backend.data.onboarding.UserOnboarding.prisma")
    prisma.return_value.upsert = AsyncMock(return_value=Mock(notified=[]))
    payload = wizard_progress()

    await update_user_onboarding(
        "user-one",
        UserOnboardingUpdate.model_validate(
            {
                "wizardProgress": payload,
                "wizardRevision": 3,
                "wizardUserId": "user-one",
                "wizardWriterId": "tab-1",
                "wizardWriteSeq": 5,
            }
        ),
    )

    draft_transaction.useronboarding.update_many.assert_awaited_once_with(
        where={
            "userId": "user-one",
            "OR": [
                {"wizardRevision": 3},
                {"wizardWriterId": "tab-1", "wizardWriteSeq": {"lte": 5}},
            ],
        },
        data={
            "wizardProgress": SafeJson(payload),
            "role": "Other",
            "roleOther": "Founder",
            "wizardRevision": {"increment": 1},
            "wizardWriterId": "tab-1",
            "wizardWriteSeq": 5,
        },
    )


@pytest.mark.asyncio(loop_scope="function")
async def test_reading_draft_scopes_each_authenticated_user(mocker):
    prisma = mocker.patch("backend.data.onboarding.UserOnboarding.prisma")
    prisma.return_value.find_unique = AsyncMock(return_value=None)

    first = await get_user_onboarding("user-one")
    second = await get_user_onboarding("user-two")

    calls = prisma.return_value.find_unique.call_args_list
    assert [call.kwargs["where"] for call in calls] == [
        {"userId": "user-one"},
        {"userId": "user-two"},
    ]
    # Reads create nothing: a user with no row reads as an empty draft at the
    # column's starting revision, which the first save then matches.
    assert (first.userId, first.wizardProgress, first.wizardRevision) == (
        "user-one",
        None,
        0,
    )
    assert second.userId == "user-two"


@pytest.mark.asyncio(loop_scope="function")
async def test_unrelated_update_does_not_overwrite_draft(mocker):
    prisma = mocker.patch("backend.data.onboarding.UserOnboarding.prisma")
    prisma.return_value.upsert = AsyncMock(return_value=Mock(notified=[]))

    await update_user_onboarding("user-one", UserOnboardingUpdate(walletShown=True))

    assert prisma.return_value.upsert.call_args.kwargs["data"]["update"] == {
        "walletShown": True
    }


def test_response_exposes_nullable_typed_progress():
    schema = UserOnboarding.model_json_schema()

    assert schema["properties"]["wizardProgress"]["anyOf"] == [
        {"$ref": "#/$defs/OnboardingWizardProgress"},
        {"type": "null"},
    ]


@pytest.mark.parametrize("revision", [None, -1, "0", True])
def test_draft_requires_a_valid_revision(revision):
    with pytest.raises(ValidationError):
        UserOnboardingUpdate.model_validate(
            {
                "wizardProgress": wizard_progress(),
                "wizardRevision": revision,
                "wizardUserId": "user-one",
            }
        )


@pytest.mark.asyncio(loop_scope="function")
async def test_stale_writer_cannot_overwrite_newer_draft(mocker, draft_transaction):
    prisma = mocker.patch("backend.data.onboarding.UserOnboarding.prisma")
    prisma.return_value.upsert = AsyncMock(return_value=Mock(notified=[]))
    tx = draft_transaction
    tx.useronboarding.update_many = AsyncMock(return_value=0)

    with pytest.raises(RuntimeError, match="Onboarding progress changed"):
        await update_user_onboarding(
            "user-one",
            UserOnboardingUpdate.model_validate(
                {
                    "wizardProgress": wizard_progress(),
                    "wizardRevision": 3,
                    "wizardUserId": "user-one",
                }
            ),
        )

    tx.useronboarding.update_many.assert_awaited_once()
    tx.useronboarding.find_unique_or_raise.assert_not_awaited()
    assert prisma.return_value.upsert.await_count == 1


@pytest.mark.asyncio(loop_scope="function")
async def test_cookie_account_switch_cannot_save_previous_users_draft(
    mocker, draft_transaction
):
    read = mocker.patch(
        "backend.data.onboarding.get_user_onboarding",
        AsyncMock(return_value=Mock(notified=[])),
    )
    update = UserOnboardingUpdate.model_validate(
        {
            "wizardProgress": wizard_progress(),
            "wizardRevision": 0,
            "wizardUserId": "previous-user",
        }
    )

    with pytest.raises(RuntimeError, match="Onboarding progress changed"):
        await update_user_onboarding("authenticated-user", update)

    read.assert_not_awaited()
    draft_transaction.useronboarding.update_many.assert_not_awaited()


@pytest.mark.parametrize(
    "writer",
    [
        {"wizardWriterId": "tab-1"},
        {"wizardWriteSeq": 1},
        {"wizardWriterId": "", "wizardWriteSeq": 1},
        {"wizardWriterId": 42, "wizardWriteSeq": 1},
        {"wizardWriterId": "a" * 65, "wizardWriteSeq": 1},
        {"wizardWriterId": "a\x00b", "wizardWriteSeq": 1},
        {"wizardWriterId": "tab 1", "wizardWriteSeq": 1},
        {"wizardWriterId": "tab-1", "wizardWriteSeq": 0},
        {"wizardWriterId": "tab-1", "wizardWriteSeq": "1"},
        {"wizardWriterId": "tab-1", "wizardWriteSeq": True},
        {"wizardWriterId": "tab-1", "wizardWriteSeq": 2**31},
    ],
)
def test_draft_names_its_tab_with_a_save_number(writer):
    with pytest.raises(ValidationError):
        UserOnboardingUpdate.model_validate(
            {
                "wizardProgress": wizard_progress(),
                "wizardRevision": 0,
                "wizardUserId": "user-one",
                **writer,
            }
        )


@pytest.mark.parametrize("owner", [None, "", 42, "a" * 129])
def test_draft_requires_a_valid_captured_user(owner):
    with pytest.raises(ValidationError):
        UserOnboardingUpdate.model_validate(
            {
                "wizardProgress": wizard_progress(),
                "wizardRevision": 0,
                "wizardUserId": owner,
            }
        )


def _first_save_on(mocker, *, shown: str | None):
    prisma = mocker.patch("backend.data.onboarding.UserOnboarding.prisma")
    prisma.return_value.upsert = AsyncMock(
        return_value=Mock(notified=[], replyStepShown=shown)
    )
    prisma.return_value.update_many = AsyncMock(return_value=1)
    return prisma.return_value


@pytest.fixture(autouse=True)
def reply_step_property(mocker) -> MagicMock:
    """The person property naming the reply step shown, never sent from a
    test."""
    return mocker.patch(
        "backend.data.onboarding.set_onboarding_reply_step", new=MagicMock()
    )


async def _save_on(step: str) -> None:
    await update_user_onboarding(
        "user-one",
        UserOnboardingUpdate.model_validate(
            {
                "wizardProgress": wizard_progress(currentStep=step),
                "wizardRevision": 3,
                "wizardUserId": "user-one",
            }
        ),
    )


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize(
    "step, shown",
    [("interview", "interview"), ("painPoints", "brain_dump")],
    ids=["interview", "brain_dump"],
)
async def test_the_first_save_on_a_reply_step_records_which_one_was_shown(
    mocker, draft_transaction, step, shown
):
    table = _first_save_on(mocker, shown=None)

    await _save_on(step)

    draft_transaction.useronboarding.update_many.assert_awaited_once()
    table.update_many.assert_awaited_once_with(
        where={"userId": "user-one", "replyStepShown": None},
        data={"replyStepShown": shown, "replyStepShownAt": ANY},
    )


@pytest.mark.asyncio(loop_scope="function")
async def test_a_later_save_on_the_other_reply_step_changes_nothing(
    mocker, draft_transaction
):
    table = _first_save_on(mocker, shown="interview")

    await _save_on("painPoints")

    draft_transaction.useronboarding.update_many.assert_awaited_once()
    table.update_many.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize("step", ["role", "subscription"])
async def test_a_save_on_any_other_step_records_no_reply_step(
    mocker, draft_transaction, step
):
    table = _first_save_on(mocker, shown=None)

    await _save_on(step)

    table.update_many.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="function")
async def test_a_refused_save_records_no_reply_step(mocker, draft_transaction):
    table = _first_save_on(mocker, shown=None)
    draft_transaction.useronboarding.update_many = AsyncMock(return_value=0)

    with pytest.raises(RuntimeError, match="Onboarding progress changed"):
        await _save_on("interview")

    table.update_many.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="function")
async def test_a_reply_step_that_cannot_be_recorded_never_fails_the_save(
    mocker, draft_transaction, caplog
):
    table = _first_save_on(mocker, shown=None)
    table.update_many = AsyncMock(side_effect=ConnectionError("database is down"))
    saved = Mock(name="saved")
    draft_transaction.useronboarding.find_unique_or_raise = AsyncMock(
        return_value=saved
    )

    with caplog.at_level(logging.WARNING):
        result = await update_user_onboarding(
            "user-one",
            UserOnboardingUpdate.model_validate(
                {
                    "wizardProgress": wizard_progress(currentStep="interview"),
                    "wizardRevision": 3,
                    "wizardUserId": "user-one",
                }
            ),
        )

    assert result is saved
    assert "Onboarding reply step not recorded" in caplog.text
    assert "ConnectionError" in caplog.text


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize(
    "step, shown",
    [("interview", "interview"), ("painPoints", "brain_dump")],
    ids=["interview", "brain_dump"],
)
async def test_the_first_save_on_a_reply_step_sets_the_person_property_once(
    mocker, draft_transaction, reply_step_property, step, shown
):
    _first_save_on(mocker, shown=None)

    await _save_on(step)

    reply_step_property.assert_called_once_with(user_id="user-one", step=shown)


@pytest.mark.asyncio(loop_scope="function")
async def test_a_later_save_on_a_reply_step_sends_no_person_property(
    mocker, draft_transaction, reply_step_property
):
    _first_save_on(mocker, shown="interview")

    await _save_on("painPoints")

    reply_step_property.assert_not_called()


@pytest.mark.asyncio(loop_scope="function")
async def test_a_reply_step_another_save_recorded_first_sends_no_person_property(
    mocker, draft_transaction, reply_step_property
):
    table = _first_save_on(mocker, shown=None)
    table.update_many = AsyncMock(return_value=0)

    await _save_on("interview")

    reply_step_property.assert_not_called()


@pytest.mark.asyncio(loop_scope="function")
async def test_a_reply_step_property_that_cannot_be_sent_never_fails_the_save(
    mocker, draft_transaction, reply_step_property, caplog
):
    _first_save_on(mocker, shown=None)
    reply_step_property.side_effect = RuntimeError("analytics down")
    saved = Mock(name="saved")
    draft_transaction.useronboarding.find_unique_or_raise = AsyncMock(
        return_value=saved
    )

    with caplog.at_level(logging.WARNING):
        result = await update_user_onboarding(
            "user-one",
            UserOnboardingUpdate.model_validate(
                {
                    "wizardProgress": wizard_progress(currentStep="interview"),
                    "wizardRevision": 3,
                    "wizardUserId": "user-one",
                }
            ),
        )

    assert result is saved
    assert "Onboarding reply step not sent" in caplog.text
