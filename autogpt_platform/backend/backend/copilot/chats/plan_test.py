"""The one plan check of every chat entry point (``plan.py``).

A chat that passes no paywall, on the person's own AI connection or an
onboarding interview, is still refused once its organization's plan has
ended. Every chat module admits a turn only through ``admit_chat_turn``,
the chat routes and the chat service their sends and starts run through
(``backend.copilot.chats``) alike, and the tests below hold them to it.
"""

import ast
import pathlib
from unittest.mock import AsyncMock

import pytest
import pytest_mock
from fastapi import HTTPException

from backend.copilot.chats import plan
from backend.copilot.chats.refusals import ChatRefusal

# Modules are named by their path in the ``backend`` package.
_BACKEND = pathlib.Path(plan.__file__).parents[2]
_CHAT_FOLDERS = ("api/features/chat", "copilot/chats")
_HELPER = "copilot/chats/plan.py"
_GATES = frozenset(
    {"enforce_entitlement", "refuse_if_org_plan_ended", "require_entitlement"}
)


@pytest.mark.parametrize(
    "route, interview, paywall_asked, plan_asked",
    [
        ("platform", False, True, False),
        ("platform", True, False, True),
        ("codex", False, False, True),
        ("microsoft_365_copilot", False, False, True),
        ("codex", True, False, True),
    ],
    ids=[
        "platform-the-orgs-paywall-refuses-an-ended-plan-itself",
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
    paywall_asked: bool,
    plan_asked: bool,
):
    paywall = mocker.patch.object(plan, "enforce_entitlement", AsyncMock())
    plan_ended = mocker.patch.object(plan, "refuse_if_org_plan_ended", AsyncMock())

    await plan.admit_chat_turn(
        "user-1",
        "chat-org",
        route=route,
        action="send messages",
        interview=interview,
        on_screen="open-org",
    )

    if paywall_asked:
        paywall.assert_awaited_once_with(
            "user-1", "chat-org", name_the_owner=True, on_screen="open-org"
        )
    else:
        paywall.assert_not_awaited()
    if plan_asked:
        plan_ended.assert_awaited_once_with(
            "user-1",
            "chat-org",
            action="send messages",
            name_the_owner=True,
            on_screen="open-org",
        )
    else:
        plan_ended.assert_not_awaited()


# Chat modules that call a gate themselves, each with why: what they gate is
# not a chat turn. Anything that starts a turn goes through admit_chat_turn.
_GATES_OF_THEIR_OWN = {
    "api/features/chat/speech.py": (
        "voice transcription is a paid feature, not a chat turn; its paywall "
        "refuses an ended plan itself"
    ),
}


def _chat_modules() -> list[str]:
    """Every chat module but the helper itself and the tests."""
    return sorted(
        module
        for folder in _CHAT_FOLDERS
        for path in (_BACKEND / folder).glob("*.py")
        if (module := path.relative_to(_BACKEND).as_posix()) != _HELPER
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
    return ast.parse((_BACKEND / module).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "status, code",
    [
        (402, "plan_required"),
        (403, "organization_not_available"),
        (503, "temporarily_unavailable"),
    ],
)
async def test_a_plan_checks_http_refusal_keeps_a_code_for_its_status(
    mocker: pytest_mock.MockerFixture, status: int, code: str
):
    """The plan check answers some refusals as HTTP errors: each keeps the
    web's answer and gets the code its status means."""
    refusal = HTTPException(status_code=status, detail="As the paywall says")
    mocker.patch.object(plan, "enforce_entitlement", AsyncMock(side_effect=refusal))

    with pytest.raises(ChatRefusal) as refused:
        await plan.admit_chat_turn(
            "user-1", "chat-org", route="platform", action="send messages"
        )

    assert (refused.value.code, refused.value.status_code, refused.value.detail) == (
        code,
        status,
        "As the paywall says",
    )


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
        "plan.admit_chat_turn, or say in _GATES_OF_THEIR_OWN why it is "
        "no chat turn"
    )


@pytest.mark.parametrize(
    "module",
    [
        "api/features/chat/routes.py",
        "api/features/chat/continuation.py",
        "copilot/chats/send.py",
        "copilot/chats/start.py",
    ],
)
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


# The paywall. A route may depend on it (``Depends(enforce_payment_paywall)``),
# which gates the whole route for every chat and AI connection alike, so it
# can't let a turn skip the plan. Called in a handler, it could gate a chat on
# the platform's models alone, and one on the person's own connection would
# then skip ``refuse_if_org_plan_ended``.
_PAYWALLS = frozenset({"enforce_payment_paywall", "is_user_paywalled"})

# Chat functions that use the paywall without gating anything, each with why.
_PAYWALL_READS = {
    ("copilot/chats/admission.py", "read_paywall_state"): (
        "warms the request's shared reads, its errors swallowed; the route's "
        "own check still decides"
    ),
}


@pytest.mark.parametrize(
    "module", [name for name in _chat_modules() if name not in _GATES_OF_THEIR_OWN]
)
def test_no_chat_module_calls_the_paywall_itself(module: str):
    """So a new entry point can't gate its turn with the paywall alone."""
    used = _paywall_uses(module)

    assert not used, (
        f"{module} uses {used} outside a route dependency; admit a chat turn "
        "with plan.admit_chat_turn, or say in _PAYWALL_READS why the "
        "function gates nothing"
    )


def test_each_paywall_read_still_uses_the_paywall():
    """A function listed here that no longer uses the paywall comes off the
    list, so the list can't hide a gate later."""
    stale = [
        f"{module}:{function}"
        for module, function in _PAYWALL_READS
        if module not in _chat_modules()
        or not _paywall_names_in(_function(_parsed(module), function))
    ]

    assert not stale, f"Drop these from _PAYWALL_READS: {stale}"


def _paywall_uses(module: str) -> list[str]:
    """Where *module* names the paywall, as ``name:line``, other than as a
    route dependency or in a function listed in ``_PAYWALL_READS``."""
    tree = _parsed(module)
    allowed = {id(node) for node in _dependency_arguments(tree)}
    for listed_module, function in _PAYWALL_READS:
        if listed_module == module:
            allowed |= {
                id(node) for node in _paywall_names_in(_function(tree, function))
            }
    return sorted(
        f"{_name(node)}:{node.lineno}"
        for node in _paywall_names_in(tree)
        if id(node) not in allowed
    )


def _dependency_arguments(tree: ast.AST) -> list[ast.expr]:
    """What each ``Depends(...)`` or ``Security(...)`` in *tree* is given."""
    return [
        argument
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Name, ast.Attribute))
        and _name(node.func) in {"Depends", "Security"}
        for argument in [
            *node.args[:1],
            *(k.value for k in node.keywords if k.arg == "dependency"),
        ]
    ]


def _function(tree: ast.AST, name: str) -> ast.AST | None:
    return next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ),
        None,
    )


def _paywall_names_in(tree: ast.AST | None) -> list[ast.Name | ast.Attribute]:
    if tree is None:
        return []
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Name, ast.Attribute)) and _name(node) in _PAYWALLS
    ]


def _name(node: ast.Name | ast.Attribute) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr
