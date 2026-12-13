"""The one plan check of every chat entry point (``admission.py``).

A chat that passes no paywall, on the person's own AI connection or an
onboarding interview, is still refused once its organization's plan has
ended. Each entry point once had to remember that for itself; the chat routes
now admit a turn only through ``admit_chat_turn``, and the last test holds
them to it.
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
        paywall.assert_awaited_once_with("user-1", paywall_org)
    if plan_asked:
        plan_ended.assert_awaited_once_with(
            "user-1", "chat-org", action="send messages"
        )
    else:
        plan_ended.assert_not_awaited()


@pytest.mark.parametrize("module", ["routes.py", "continuation.py"])
def test_the_chat_routes_admit_a_turn_only_through_admit_chat_turn(module: str):
    """So a new entry point can't leave the plan out: one that gated a turn
    itself could call the paywall alone, which a chat on the person's own
    connection never reaches."""
    tree = ast.parse((_CHAT / module).read_text(encoding="utf-8"))
    called = {
        node.func.id if isinstance(node.func, ast.Name) else node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Name, ast.Attribute))
    }

    assert not called & _GATES, (
        f"{module} calls {sorted(called & _GATES)} itself; "
        "admit the turn with admission.admit_chat_turn instead"
    )
    assert "admit_chat_turn" in called
