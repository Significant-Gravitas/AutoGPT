"""The approval mode an outside app's new chat starts in, end to end through
the chat service.

An app may start a chat in the mode it would start in anyway, the expert's
own or the platform's, or in a stricter one; never in a looser one. Only the
person changes a mode, in AutoGPT. ``outside_test.py`` says how these tests
reach the chat service.
"""

import uuid
from typing import Any

import pytest

from backend.api.features.experts import experts_db
from backend.copilot.chat_client import ChatClient
from backend.copilot.chats.models import ChatCaller, NewChat, OutgoingMessage
from backend.copilot.chats.refusals import ChatRefusal
from backend.copilot.chats.start import start_chat
from backend.copilot.model import get_chat_session

from .harness import Account, World

pytestmark = pytest.mark.real_org_access

CLAUDE = ChatClient(
    kind="oauth", id="claude-app", name="Claude", credential_id=str(uuid.uuid4())
)
PLAN = OutgoingMessage(message="Plan my week")


async def test_an_app_cannot_start_an_experts_chat_looser_than_its_mode(
    w: World,
) -> None:
    w.environment.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    you = await w.account("you")
    expert = await w.expert(you)
    await experts_db.update_autopilot_mode(you.user_id, expert, "ask_first")
    app = await w.outside(you, CLAUDE)
    looser = _named(w)

    with pytest.raises(ChatRefusal) as refused:
        await start_chat(
            app, NewChat(chat_id=looser, expert_id=expert, autopilot_mode="auto"), PLAN
        )

    assert (refused.value.code, refused.value.status_code) == (
        "mode_looser_than_default",
        403,
    )
    assert await get_chat_session(looser, you.user_id) is None
    assert await _mode_of(w, you, app, expert, "ask_first") == "ask_first"
    assert await _mode_of(w, you, app, expert, None) == "ask_first"
    # AutoGPT's own chat picks any mode, as on dev.
    made = await w.request(
        you,
        "POST",
        "/api/chat/sessions",
        {"expert_id": expert, "autopilot_mode": "unsupervised"},
    )
    assert made["body"]["metadata"]["autopilot_mode"] == "unsupervised", made


async def test_an_apps_chat_starts_on_an_unsupervised_experts_own_mode(
    w: World,
) -> None:
    w.environment.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    you = await w.account("you")
    expert = await w.expert(you)
    await experts_db.update_autopilot_mode(you.user_id, expert, "unsupervised")
    app = await w.outside(you, CLAUDE)

    assert await _mode_of(w, you, app, expert, None) == "unsupervised"
    assert await _mode_of(w, you, app, expert, "unsupervised") == "unsupervised"
    assert await _mode_of(w, you, app, expert, "auto") == "auto"


async def test_an_app_asks_otto_for_the_platforms_mode_or_a_stricter_one(
    w: World,
) -> None:
    w.environment.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    you = await w.account("you")
    app = await w.outside(you, CLAUDE)

    with pytest.raises(ChatRefusal) as refused:
        await start_chat(app, NewChat(autopilot_mode="unsupervised"), PLAN)

    assert refused.value.code == "mode_looser_than_default"
    assert await _mode_of(w, you, app, None, "auto") == "auto"
    assert await _mode_of(w, you, app, None, "ask_first") == "ask_first"


async def test_with_approval_modes_off_an_app_is_held_to_the_same_rule(
    w: World,
) -> None:
    """While approval modes are off for the person a chat stores no mode of
    its own, as AutoGPT's own chat stores none; a looser pick is still
    refused."""
    w.environment.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    you = await w.account("you")
    expert = await w.expert(you)
    app = await w.outside(you, CLAUDE)

    for looser in (
        NewChat(autopilot_mode="unsupervised"),
        NewChat(expert_id=expert, autopilot_mode="unsupervised"),
    ):
        with pytest.raises(ChatRefusal) as refused:
            await start_chat(app, looser, PLAN)
        assert refused.value.code == "mode_looser_than_default"
    assert await _mode_of(w, you, app, None, "ask_first") is None
    assert await _mode_of(w, you, app, expert, "ask_first") is None


@pytest.fixture
def w(world: World) -> World:
    return world


def _named(w: World) -> str:
    chat = w.name(str(uuid.uuid4()), "<app chat>")
    w.chats.add(chat)
    return chat


async def _mode_of(
    w: World,
    you: Account,
    app: ChatCaller,
    expert: str | None,
    mode: Any,
) -> str | None:
    """The mode a chat the app starts with *mode* is stored on."""
    started = await start_chat(
        app, NewChat(chat_id=_named(w), expert_id=expert, autopilot_mode=mode), PLAN
    )
    stored = await get_chat_session(started.chat.session_id, you.user_id)
    assert stored is not None
    return stored.metadata.autopilot_mode
