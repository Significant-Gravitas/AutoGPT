"""The one plan check of every chat entry point (``admission.py``).

A chat that passes no paywall, on the person's own AI connection or an
onboarding interview, is still refused once its organization's plan has
ended. Every chat module admits a turn only through ``admit_chat_turn``,
and the tests below hold them to it.
"""

import ast
import pathlib
from unittest.mock import AsyncMock

import pytest
import pytest_mock

from backend.api.features.chat import admission

_CHAT = pathlib.Path(admission.__file__).parent
_GATES = frozenset(
    {"enforce_entitlement", "refuse_if_org_plan_ended", "require_entitlement"}
)


@pytest.mark.parametrize(
    "route, interview, expert, paywall_org, plan_asked",
    [
        ("platform", False, False, "chat-org", False),
        ("platform", False, True, None, True),
        ("platform", True, False, "unasked", True),
        ("codex", False, False, "unasked", True),
        ("microsoft_365_copilot", False, False, "unasked", True),
        ("codex", True, False, "unasked", True),
    ],
    ids=[
        "platform-the-orgs-paywall-refuses-an-ended-plan-itself",
        "platform-expert-own-plan-pays-the-experts-org-decides",
        "platform-interview-needs-no-plan",
        "chatgpt-needs-no-plan",
        "microsoft-365-copilot-needs-no-plan",
        "chatgpt-interview-needs-no-plan",
    ],
)
async def test_each_chat_passes_the_paywall_or_the_plan_ended_gate(
    mocker: pytest_mock.MockerFixture,
    route: str,
    interview: bool,
    expert: bool,
    paywall_org: str | None,
    plan_asked: bool,
):
    paywall = mocker.patch.object(admission, "enforce_entitlement", AsyncMock())
    plan_ended = mocker.patch.object(admission, "refuse_if_org_plan_ended", AsyncMock())

    await admission.admit_chat_turn(
        "user-1",
        "chat-org",
        route=route,
        action="send messages",
        interview=interview,
        expert=expert,
    )

    if paywall_org == "unasked":
        paywall.assert_not_awaited()
    else:
        paywall.assert_awaited_once_with("user-1", paywall_org, name_the_owner=True)
    if plan_asked:
        plan_ended.assert_awaited_once_with(
            "user-1", "chat-org", action="send messages", name_the_owner=True
        )
    else:
        plan_ended.assert_not_awaited()


# Chat modules that call a gate themselves, each with why: what they gate is
# not a chat turn. Anything that starts a turn goes through admit_chat_turn.
_GATES_OF_THEIR_OWN = {
    "speech.py": (
        "voice transcription is a paid feature, not a chat turn; its paywall "
        "refuses an ended plan itself"
    ),
}


def _chat_modules() -> list[str]:
    """Every chat module but the helper itself and the tests."""
    return sorted(
        path.name
        for path in _CHAT.glob("*.py")
        if path.name != "admission.py"
        and not path.name.endswith("_test.py")
        and not path.name.startswith("test_")
        and path.name != "conftest.py"
    )


def _called(module: str) -> set[str]:
    return {
        node.func.id if isinstance(node.func, ast.Name) else node.func.attr
        for node in ast.walk(_parsed(module))
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Name, ast.Attribute))
    }


def _gates_used(module: str) -> set[str]:
    """The gates *module* uses, called or only named, as in
    ``Depends(enforce_entitlement)``, which FastAPI calls for it."""
    return _GATES & {
        node.id if isinstance(node, ast.Name) else node.attr
        for node in ast.walk(_parsed(module))
        if isinstance(node, (ast.Name, ast.Attribute))
    }


def _parsed(module: str) -> ast.Module:
    return ast.parse((_CHAT / module).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "module", [name for name in _chat_modules() if name not in _GATES_OF_THEIR_OWN]
)
def test_no_chat_module_gates_a_turn_itself(module: str):
    """So a new entry point, in whichever chat module, can't leave the plan
    out: one that gated a turn itself could call the paywall alone, which a
    chat on the person's own connection never reaches."""
    gated = _gates_used(module)

    assert not gated, (
        f"{module} uses {sorted(gated)} itself; admit a chat turn with "
        "admission.admit_chat_turn, or say in _GATES_OF_THEIR_OWN why it is "
        "no chat turn"
    )


@pytest.mark.parametrize("module", ["routes.py", "continuation.py"])
def test_the_chat_entry_points_admit_their_turns_through_admit_chat_turn(
    module: str,
):
    assert "admit_chat_turn" in _called(module)


def test_each_module_with_gates_of_its_own_still_has_them():
    """A module listed here that no longer gates anything comes off the list,
    so the list can't hide a chat turn later."""
    stale = [
        name
        for name in _GATES_OF_THEIR_OWN
        if name not in _chat_modules() or not _gates_used(name)
    ]

    assert not stale, f"Drop these from _GATES_OF_THEIR_OWN: {stale}"
