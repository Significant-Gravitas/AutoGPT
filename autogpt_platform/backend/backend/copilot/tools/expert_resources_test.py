import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.experts.models import (
    AlreadyThere,
    ExpertCredentialRef,
    ExpertWorkflowRef,
    InstalledExpertWorkflow,
)
from backend.copilot.context import set_turn_unattended
from backend.copilot.model import PENDING_QUESTION_MAX_LENGTH, ChatSession
from backend.copilot.tools.expert_resources import (
    MAX_CREDENTIAL_ID_LENGTH,
    MAX_PROVIDER_SLUG_LENGTH,
    CredentialGrantRequestedResponse,
    ExpertCredentialsResponse,
    ExpertWorkflowResponse,
    GrantExpertCredentialTool,
    InstallExpertWorkflowTool,
    RemoveExpertWorkflowTool,
    RequestCredentialGrantTool,
    RevokeExpertCredentialTool,
)
from backend.copilot.tools.models import ErrorResponse
from backend.util.exceptions import ConflictError, NotFoundError

_PATH = "backend.copilot.tools.expert_resources"
_SCOPE = "backend.copilot.tools.expert_scope"


def _ref():
    return ExpertWorkflowRef(
        id="wf-1",
        store_listing_version_id=None,
        library_agent_id="lib-1",
        graph_id="graph-1",
        name="Digest",
        description=None,
    )


def _installed(already_there: AlreadyThere | None = None):
    return InstalledExpertWorkflow(**dict(_ref()), already_there=already_there)


def _cred():
    return ExpertCredentialRef(
        credential_id="cred-1", provider="github", title="GH", type="api_key"
    )


@pytest.fixture
def experts():
    db = MagicMock()
    db.get_expert = AsyncMock(
        side_effect=lambda user_id, expert_id, **_: (
            MagicMock(id=expert_id, workflows=[_ref()])
            if expert_id in {"expert-a", "expert-b"}
            else None
        )
    )
    db.install_workflow = AsyncMock(return_value=_installed())
    db.settle_credential_seed = AsyncMock()
    db.remove_workflow = AsyncMock(return_value=[])
    db.grant_expert_credentials = AsyncMock(return_value=[_cred()])
    db.revoke_expert_credential = AsyncMock(return_value=[])
    with (
        patch(f"{_PATH}.experts_db", return_value=db),
        patch(f"{_SCOPE}.experts_db", return_value=db),
    ):
        yield db


def _session(expert_id: str | None) -> ChatSession:
    return ChatSession.new("user-1", dry_run=False, expert_id=expert_id)


# Chats nobody is typing in: an automation's, a legacy one, and a scheduled
# turn fired into the user's own chat.
_NOBODY_TYPING = (
    "origin, scheduled",
    [("automation", False), (None, False), ("interactive", True)],
)


async def test_expert_installs_out_of_the_accounts_library_onto_itself(experts):
    """The posted ownership rules allow it: "install a workflow from the owner's
    library or the marketplace". What stops it widening its own access is the
    grant seed, settled before the install lands, not a refusal here."""
    result = await InstallExpertWorkflowTool()._execute(
        "user-1", _session("expert-a"), library_agent_id="lib-1"
    )
    assert isinstance(result, ExpertWorkflowResponse)
    assert result.expert_id == "expert-a"
    experts.install_workflow.assert_awaited_once_with(
        "user-1", "expert-a", library_agent_id="lib-1", store_listing_version_id=None
    )


@pytest.mark.parametrize(
    "already_there, says",
    [
        (None, "Installed 'Digest'"),
        ("this_version", "had 'Digest' already, so nothing was installed"),
        ("older_version", "Before you run it, offer the user the newer one"),
        ("newer_version", "in a newer version, so nothing was installed"),
    ],
)
async def test_the_answer_says_whether_something_was_installed(
    experts, already_there: AlreadyThere | None, says: str
):
    experts.install_workflow.return_value = _installed(already_there)

    result = await InstallExpertWorkflowTool()._execute(
        "user-1", _session("expert-a"), library_agent_id="lib-1"
    )

    assert isinstance(result, ExpertWorkflowResponse)
    assert says in result.message
    assert "library_agent_id='lib-1'" in result.message


@pytest.mark.parametrize("error", [NotFoundError, ConflictError, ValueError])
async def test_otto_reads_why_nothing_was_installed(experts, error: type[Exception]):
    experts.install_workflow.side_effect = error("It changed meanwhile. Try again.")

    result = await InstallExpertWorkflowTool()._execute(
        "user-1", _session("expert-a"), library_agent_id="lib-1"
    )

    assert isinstance(result, ErrorResponse)
    assert result.message == "It changed meanwhile. Try again."


async def test_expert_installs_a_marketplace_agent_onto_itself(experts):
    """A marketplace agent is public, so self-install stays open."""
    details = MagicMock(store_listing_version_id="slv-9")
    with patch(
        f"{_PATH}.fetch_graph_from_store_slug",
        new=AsyncMock(return_value=(MagicMock(), details)),
    ):
        result = await InstallExpertWorkflowTool()._execute(
            "user-1", _session("expert-a"), username_agent_slug="creator/digest"
        )
    assert isinstance(result, ExpertWorkflowResponse)
    assert result.expert_id == "expert-a"
    experts.install_workflow.assert_awaited_once_with(
        "user-1", "expert-a", library_agent_id=None, store_listing_version_id="slv-9"
    )


async def test_expert_cannot_install_onto_another_expert(experts):
    result = await InstallExpertWorkflowTool()._execute(
        "user-1", _session("expert-a"), library_agent_id="lib-1", expert_id="expert-b"
    )
    assert isinstance(result, ErrorResponse) and result.error == "access_denied"
    experts.install_workflow.assert_not_awaited()


async def test_autopilot_installs_marketplace_agent_by_slug(experts):
    details = MagicMock(store_listing_version_id="slv-9")
    with patch(
        f"{_PATH}.fetch_graph_from_store_slug",
        new=AsyncMock(return_value=(MagicMock(), details)),
    ):
        result = await InstallExpertWorkflowTool()._execute(
            "user-1",
            _session(None),
            username_agent_slug="creator/digest",
            expert_id="expert-b",
        )
    assert isinstance(result, ExpertWorkflowResponse)
    experts.install_workflow.assert_awaited_once_with(
        "user-1", "expert-b", library_agent_id=None, store_listing_version_id="slv-9"
    )


async def test_autopilot_must_name_the_expert(experts):
    result = await InstallExpertWorkflowTool()._execute(
        "user-1", _session(None), library_agent_id="lib-1"
    )
    assert isinstance(result, ErrorResponse) and result.error == "expert_required"


async def test_install_needs_exactly_one_source(experts):
    result = await InstallExpertWorkflowTool()._execute(
        "user-1",
        _session("expert-a"),
        library_agent_id="lib-1",
        username_agent_slug="a/b",
    )
    assert isinstance(result, ErrorResponse)
    experts.install_workflow.assert_not_awaited()


async def test_remove_by_library_agent_id(experts):
    result = await RemoveExpertWorkflowTool()._execute(
        "user-1", _session("expert-a"), library_agent_id="lib-1"
    )
    assert isinstance(result, ExpertWorkflowResponse)
    experts.remove_workflow.assert_awaited_once_with("user-1", "expert-a", "wf-1")


async def test_remove_unknown_workflow_is_refused(experts):
    result = await RemoveExpertWorkflowTool()._execute(
        "user-1", _session("expert-a"), workflow_id="nope"
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "workflow_not_installed"
    experts.remove_workflow.assert_not_awaited()


async def test_autopilot_grants_and_revokes(experts):
    granted = await GrantExpertCredentialTool()._execute(
        "user-1", _session(None), expert_id="expert-a", credential_id="cred-1"
    )
    revoked = await RevokeExpertCredentialTool()._execute(
        "user-1", _session(None), expert_id="expert-a", credential_id="cred-1"
    )
    assert isinstance(granted, ExpertCredentialsResponse)
    assert isinstance(revoked, ExpertCredentialsResponse)
    experts.grant_expert_credentials.assert_awaited_once_with(
        "user-1", "expert-a", ["cred-1"]
    )
    experts.revoke_expert_credential.assert_awaited_once_with(
        "user-1", "expert-a", "cred-1"
    )


async def test_expert_cannot_grant_to_another_expert(experts):
    result = await GrantExpertCredentialTool()._execute(
        "user-1", _session("expert-a"), expert_id="expert-b", credential_id="cred-1"
    )
    assert isinstance(result, ErrorResponse) and result.error == "access_denied"
    experts.grant_expert_credentials.assert_not_awaited()


async def test_grant_rejects_foreign_credential(experts):
    experts.grant_expert_credentials.side_effect = ValueError("Not your credentials")
    result = await GrantExpertCredentialTool()._execute(
        "user-1", _session(None), expert_id="expert-a", credential_id="x"
    )
    assert isinstance(result, ErrorResponse) and "Not your" in result.message


async def test_list_expert_workflows_for_own_expert(experts):
    from backend.copilot.tools.expert_resources import (
        ExpertWorkflowsResponse,
        ListExpertWorkflowsTool,
    )

    result = await ListExpertWorkflowsTool()._execute("user-1", _session("expert-a"))
    assert isinstance(result, ExpertWorkflowsResponse)
    assert [w.id for w in result.workflows] == ["wf-1"]
    assert "wf-1" in result.message


async def test_autopilot_lists_an_experts_credentials(experts):
    from backend.copilot.tools.expert_resources import ListExpertCredentialsTool

    experts.list_expert_credentials = AsyncMock(return_value=[_cred()])
    result = await ListExpertCredentialsTool()._execute(
        "user-1", _session(None), expert_id="expert-b"
    )
    assert isinstance(result, ExpertCredentialsResponse)
    assert "cred-1" in result.message
    experts.list_expert_credentials.assert_awaited_once_with("user-1", "expert-b")


async def test_grant_request_keeps_what_it_records_short(
    experts, caplog: pytest.LogCaptureFixture
):
    chat = MagicMock()
    chat.set_session_pending_question = AsyncMock()
    session = _session("expert-a")
    tool = RequestCredentialGrantTool()
    with (
        patch(f"{_PATH}.chat_db", return_value=chat),
        caplog.at_level(logging.ERROR, logger="backend.copilot.limit_report"),
    ):
        result = await tool._execute(
            "user-1",
            session,
            credential_id="c" * MAX_CREDENTIAL_ID_LENGTH,
            provider="p" * PENDING_QUESTION_MAX_LENGTH,
        )
    assert session.metadata.pending_question is not None
    assert len(session.metadata.pending_question.text) <= PENDING_QUESTION_MAX_LENGTH
    assert isinstance(result, CredentialGrantRequestedResponse)
    assert result.provider is not None
    assert (len(result.credential_id), len(result.provider)) == (
        MAX_CREDENTIAL_ID_LENGTH,
        MAX_PROVIDER_SLUG_LENGTH,
    )
    event = tool.activity_event(session, result)
    assert event is not None and event.object_id is not None
    assert event.provider is not None
    assert (len(event.object_id), len(event.provider)) == (
        MAX_CREDENTIAL_ID_LENGTH,
        MAX_PROVIDER_SLUG_LENGTH,
    )
    # The cut reaches Sentry as an ERROR, with the sizes and no provider slug.
    [hit] = [r.json_fields for r in caplog.records if r.levelno == logging.ERROR]
    assert hit == {
        "copilot_limit": "grant_provider_length",
        "size": PENDING_QUESTION_MAX_LENGTH,
        "cap": MAX_PROVIDER_SLUG_LENGTH,
        "user_id": "user-1",
    }


async def test_a_grant_request_refuses_an_id_it_cannot_record_whole(
    experts, caplog: pytest.LogCaptureFixture
):
    """The grant is looked up by exactly this id, so a longer one is refused
    rather than cut down to an id no credential has."""
    chat = MagicMock()
    chat.set_session_pending_question = AsyncMock()
    session = _session("expert-a")
    with (
        patch(f"{_PATH}.chat_db", return_value=chat),
        caplog.at_level(logging.ERROR, logger="backend.copilot.limit_report"),
    ):
        result = await RequestCredentialGrantTool()._execute(
            "user-1",
            session,
            credential_id="c" * (MAX_CREDENTIAL_ID_LENGTH + 1),
            provider="github",
        )

    assert isinstance(result, ErrorResponse)
    assert session.metadata.pending_question is None
    chat.set_session_pending_question.assert_not_awaited()
    [hit] = [r.json_fields for r in caplog.records if r.levelno == logging.ERROR]
    assert hit == {
        "copilot_limit": "grant_credential_id_length",
        "size": MAX_CREDENTIAL_ID_LENGTH + 1,
        "cap": MAX_CREDENTIAL_ID_LENGTH,
        "user_id": "user-1",
    }
    assert not any("cccc" in record.getMessage() for record in caplog.records)


async def test_expert_requests_a_grant_and_leaves_a_pending_question(experts):
    from backend.copilot.tools.expert_resources import (
        CredentialGrantRequestedResponse,
        RequestCredentialGrantTool,
    )

    chat = MagicMock()
    chat.set_session_pending_question = AsyncMock()
    session = _session("expert-a")
    with patch(f"{_PATH}.chat_db", return_value=chat):
        result = await RequestCredentialGrantTool()._execute(
            "user-1", session, credential_id="cred-9", provider="github", reason="push"
        )
    assert isinstance(result, CredentialGrantRequestedResponse)
    assert session.metadata.pending_question is not None
    assert "cred-9" in session.metadata.pending_question.text
    chat.set_session_pending_question.assert_awaited_once()
    event = RequestCredentialGrantTool().activity_event(session, result)
    assert event is not None and event.category == "INTEGRATION"
    assert event.expert_id == "expert-a" and event.object_id == "cred-9"


async def test_personal_autopilot_cannot_request_a_grant(experts):
    from backend.copilot.tools.expert_resources import RequestCredentialGrantTool

    result = await RequestCredentialGrantTool()._execute(
        "user-1", _session(None), credential_id="cred-9"
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "not_an_expert_session"


async def test_remove_rejects_conflicting_selectors(experts):
    result = await RemoveExpertWorkflowTool()._execute(
        "user-1", _session("expert-a"), workflow_id="wf-1", library_agent_id="lib-1"
    )
    assert isinstance(result, ErrorResponse)
    experts.remove_workflow.assert_not_awaited()


async def test_grant_request_fails_when_it_cannot_be_recorded(experts):
    from backend.copilot.tools.expert_resources import RequestCredentialGrantTool

    chat = MagicMock()
    chat.set_session_pending_question = AsyncMock(side_effect=RuntimeError("db"))
    session = _session("expert-a")
    with patch(f"{_PATH}.chat_db", return_value=chat):
        result = await RequestCredentialGrantTool()._execute(
            "user-1", session, credential_id="cred-9"
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "request_not_recorded"
    assert session.metadata.pending_question is None


async def test_expert_cannot_grant_itself(experts):
    result = await GrantExpertCredentialTool()._execute(
        "user-1", _session("expert-a"), expert_id="expert-a", credential_id="cred-1"
    )
    assert isinstance(result, ErrorResponse) and result.error == "access_denied"
    experts.grant_expert_credentials.assert_not_awaited()


@pytest.mark.parametrize(
    "origin, scheduled, refusal",
    [
        ("automation", False, "started by an automation"),
        (None, False, "started by an automation"),
        ("interactive", True, "did not start this turn"),
    ],
)
@pytest.mark.parametrize(
    "tool",
    [GrantExpertCredentialTool(), RevokeExpertCredentialTool()],
    ids=["grant", "revoke"],
)
async def test_grants_change_only_in_a_chat_the_user_is_typing_in(
    experts, tool, origin, scheduled, refusal
):
    """Each case meets its own refusal, the origin guard's or the scheduled
    turn's. ``test_autopilot_grants_and_revokes`` is the arm the user types in."""
    session = _session(None)
    session.metadata.origin = origin
    set_turn_unattended(session, scheduled=scheduled)
    result = await tool._execute(
        "user-1", session, expert_id="expert-a", credential_id="cred-1"
    )
    assert isinstance(result, ErrorResponse)
    assert refusal in result.message
    experts.grant_expert_credentials.assert_not_awaited()
    experts.revoke_expert_credential.assert_not_awaited()


async def test_expert_install_settles_its_grants_before_the_workflow_lands(experts):
    order: list[str] = []
    experts.settle_credential_seed.side_effect = lambda *_: order.append("settle")
    experts.install_workflow.side_effect = lambda *_, **__: (
        order.append("install") or _installed()
    )
    # The library path, because that is the one an expert can aim at any
    # credential the owner holds: the seed must be stamped before it lands.
    result = await InstallExpertWorkflowTool()._execute(
        "user-1", _session("expert-a"), library_agent_id="lib-1"
    )
    assert isinstance(result, ExpertWorkflowResponse)
    assert order == ["settle", "install"]
    experts.settle_credential_seed.assert_awaited_once_with("user-1", "expert-a")


async def test_autopilot_install_does_not_touch_the_experts_grants(experts):
    result = await InstallExpertWorkflowTool()._execute(
        "user-1", _session(None), expert_id="expert-a", library_agent_id="lib-1"
    )
    assert isinstance(result, ExpertWorkflowResponse)
    experts.settle_credential_seed.assert_not_awaited()


@pytest.mark.parametrize(*_NOBODY_TYPING)
async def test_an_install_from_a_chat_nobody_types_in_settles_the_grants_first(
    experts, origin, scheduled
):
    """The arm the user types in is the test above."""
    order: list[str] = []
    experts.settle_credential_seed.side_effect = lambda *_: order.append("settle")
    experts.install_workflow.side_effect = lambda *_, **__: (
        order.append("install") or _installed()
    )
    session = _session(None)
    session.metadata.origin = origin
    set_turn_unattended(session, scheduled=scheduled)
    result = await InstallExpertWorkflowTool()._execute(
        "user-1", session, expert_id="expert-a", library_agent_id="lib-1"
    )
    assert isinstance(result, ExpertWorkflowResponse)
    assert order == ["settle", "install"]
    experts.settle_credential_seed.assert_awaited_once_with("user-1", "expert-a")


async def test_a_grant_request_is_a_different_response_type_from_a_grant_list():
    """Both carried ResponseType.EXPERT_CREDENTIALS while holding different
    fields, so a consumer discriminating on `type` could not tell a request
    for one credential from the list of everything granted."""
    assert (
        CredentialGrantRequestedResponse.model_fields["type"].default
        != ExpertCredentialsResponse.model_fields["type"].default
    )


async def test_remove_says_which_triggers_it_stopped(experts):
    """A cron that survives the uninstall keeps spending, so the tool has to
    name what it stopped rather than report a clean removal."""
    experts.remove_workflow = AsyncMock(return_value=["Daily wire transfer"])
    result = await RemoveExpertWorkflowTool()._execute(
        "user-1", _session("expert-a"), library_agent_id="lib-1"
    )
    assert isinstance(result, ExpertWorkflowResponse)
    assert "Also stopped: Daily wire transfer." in result.message
