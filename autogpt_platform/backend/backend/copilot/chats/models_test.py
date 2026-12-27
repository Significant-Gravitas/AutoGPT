"""Who a chat operation acts for, and the chat a start names: the parts of the
chat service's models no route reaches yet."""

import uuid
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from backend.copilot.chat_client import ChatClient
from backend.copilot.chats.models import ChatCaller, NewChat

CLAUDE = ChatClient(
    kind="oauth", id="claude-app", name="Claude", credential_id=str(uuid.uuid4())
)


def test_a_caller_is_built_as_one_kind_or_the_other() -> None:
    web = ChatCaller.web("user-1", "org-1", "team-1", impersonated=True)
    app = ChatCaller.app("user-1", "org-1", None, CLAUDE)

    assert (web.client, web.impersonated, web.team_id) == (None, True, "team-1")
    assert (app.client, app.impersonated, app.team_id) == (CLAUDE, False, None)
    for unchosen in (
        lambda: ChatCaller(user_id="user-1", organization_id="org-1"),
        lambda: ChatCaller.model_validate(
            {"user_id": "user-1", "organization_id": "org-1"}
        ),
    ):
        with pytest.raises(ValidationError, match="ChatCaller.web or ChatCaller.app"):
            unchosen()


@pytest.mark.parametrize(
    "build",
    [
        lambda: ChatCaller.web("", "org-1"),
        lambda: ChatCaller.web("user-1", ""),
        lambda: ChatCaller.app("user-1", "", None, CLAUDE),
    ],
    ids=["no user", "no organization", "an app's, no organization"],
)
def test_a_caller_acts_for_someone_somewhere(build: Callable[[], object]) -> None:
    with pytest.raises(ValidationError):
        build()


def test_a_caller_is_built_and_copied_only_through_its_checks() -> None:
    app = ChatCaller.app("user-1", "org-1", "team-1", CLAUDE)

    with pytest.raises(TypeError, match="ChatCaller.web or ChatCaller.app"):
        ChatCaller.model_construct(user_id="user-1", organization_id="org-1")
    with pytest.raises(TypeError, match="model_copy"):
        app.copy(update={"client": None})


def test_an_apps_caller_names_its_app() -> None:
    """Without one it would be taken for AutoGPT's own caller."""
    no_app: Any = None

    with pytest.raises(ValidationError, match="names its app"):
        ChatCaller.app("user-1", "org-1", None, no_app)


def test_a_caller_is_never_changed_in_place() -> None:
    caller = ChatCaller.app("user-1", "org-1", "team-1", CLAUDE)

    with pytest.raises(ValidationError):
        caller.team_id = None


def test_an_apps_caller_never_changes_its_app_in_place() -> None:
    """Nor the app it was given, which is the same one."""
    connection = CLAUDE.credential_id
    caller = ChatCaller.app("user-1", "org-1", "team-1", CLAUDE)
    assert caller.client is not None

    with pytest.raises(ValidationError):
        caller.client.credential_id = "another connection"
    assert (caller.client.credential_id, CLAUDE.credential_id) == (
        connection,
        connection,
    )


def test_a_copy_moves_where_its_caller_acts_and_nothing_else() -> None:
    web = ChatCaller.web("user-1", "org-1", "team-1")
    app = ChatCaller.app("user-1", "org-1", "team-1", CLAUDE)

    assert web.model_copy(update={"team_id": "team-2"}) == ChatCaller.web(
        "user-1", "org-1", "team-2"
    )
    with pytest.raises(ValueError, match="same kind of caller"):
        app.model_copy(update={"client": None})
    with pytest.raises(ValueError, match="same kind of caller"):
        web.model_copy(update={"client": CLAUDE})
    with pytest.raises(ValueError, match="same user"):
        app.model_copy(update={"user_id": "user-2"})


def test_an_apps_caller_stays_in_the_workspace_its_credential_acts_in() -> None:
    app = ChatCaller.app("user-1", "org-1", "team-1", CLAUDE)

    for moved in ({"team_id": "team-2"}, {"team_id": None}, {"organization_id": "o"}):
        with pytest.raises(ValueError, match="its own workspace"):
            app.model_copy(update=moved)
    # The same workspace again is the same caller, and a new one.
    same = app.model_copy(update={"team_id": "team-1"}, deep=True)
    assert same == app
    assert same is not app and same.client is not app.client


def test_an_apps_caller_is_never_an_admin_acting_as_the_user() -> None:
    app = ChatCaller.app("user-1", "org-1", None, CLAUDE)

    with pytest.raises(ValidationError, match="never impersonated"):
        app.model_copy(update={"impersonated": True})


@pytest.mark.parametrize("chat_id", ["chat-1", "../chat", "a b", ""])
def test_a_new_chats_id_is_a_uuid(chat_id: str) -> None:
    with pytest.raises(ValidationError):
        NewChat(chat_id=chat_id)


def test_a_new_chats_uuid_is_written_as_uuids_are() -> None:
    chat_id = uuid.uuid4()

    assert NewChat(chat_id=str(chat_id).upper()).chat_id == str(chat_id)
    assert NewChat(chat_id=f"{{{chat_id}}}").chat_id == str(chat_id)
