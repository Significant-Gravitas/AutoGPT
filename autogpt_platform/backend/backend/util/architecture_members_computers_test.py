"""Every way to a member's own computer asks the chat's organization.

An organization can keep its members' own computers out of it, or Otto off
their screens (``api/features/local_executor/organization.py``). A way to a
computer that forgets to ask stays open whatever the owner turned off, and
nothing else would show it. So a function that uses one asks, or only functions
that ask can call it, or it is listed below with why it needn't. This looks for the
question, not for whether every path through the function comes past it.
"""

import ast
from collections.abc import Iterator

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _iter_backend_py_files,
    _parsed,
)

# What leads from the platform to a connected computer, or to what one said of
# itself as it connected. The modules that make these are not scanned.
_WAYS = frozenset(
    {
        "activate_machine_session",
        "attach_machine_session",
        "chat_computer_connected",
        "detach_machine_session",
        "find_chat_channel",
        "get_local_pc_relay",
        "get_machine_presence",
        "get_shim_manager",
        "list_machine_presences",
        "machine_rpc",
        "restore_machine_session",
    }
)
_MAKE_THEM = "copilot/tools/local_pc_"
# Reads what those make, for the turn and for the check before a message is
# taken, so it is scanned like any other module.
_READS_THEM = "copilot/tools/local_pc_reach.py"
_ASKING = frozenset(
    {
        "organization_rule",
        "require_computers",
        "require_screens",
        "screens_refused_to_otto",
        # The status route's own words for it.
        "_refused_by_organization",
    }
)

_LETS_GO = "only lets go of the computer"
_THE_PERSONS = "the computer's connection is its person's, not an organization's"
_ONLY_SEES_IT_CONNECTED = (
    "only reads whether the chat's computer is connected, to turn a message away "
    "before it is stored; the turn asks before it reaches the computer"
)
_NEED_NOT_ASK = {
    ("api/features/chat/routes.py", "_best_effort_close_folder_channel"): _LETS_GO,
    ("api/features/chat/routes.py", "_best_effort_detach_local_session"): _LETS_GO,
    ("api/features/chat/routes.py", "delete_session"): _LETS_GO,
    ("api/features/chat/routes.py", "remove_local_folder"): _LETS_GO,
    ("api/features/local_executor/routes.py", "_release_reviewed_local_shim"): _LETS_GO,
    (
        "api/features/local_executor/websocket.py",
        "local_executor_machine_ws",
    ): _THE_PERSONS,
    ("api/features/local_executor/websocket.py", "local_executor_ws"): _THE_PERSONS,
    ("api/features/oauth.py", "_push_shim_revocation"): _THE_PERSONS,
    ("copilot/sdk/service.py", "_detach_turn_local_executor_unshielded"): _LETS_GO,
    (
        "copilot/chats/admission.py",
        "refuse_disconnected_computer",
    ): _ONLY_SEES_IT_CONNECTED,
    (
        "copilot/tools/local_pc_reach.py",
        "chat_computer_connected",
    ): _ONLY_SEES_IT_CONNECTED,
}


def test_every_way_to_a_members_computer_asks_their_organization():
    ways = {
        (path, function): _is_asked_first(function, calls)
        for path, calls in _calls_by_function()
        for function, called in calls.items()
        if called & _WAYS
    }
    # Making a chat, adding a folder, the list, the browser, the status and a
    # turn's set-up, at the least; a scan that sees none of it proves nothing.
    assert sum(ways.values()) >= 6, ways

    unasked = {way for way, asked in ways.items() if not asked}
    assert not unasked - set(_NEED_NOT_ASK), (
        "These reach a member's computer and never ask whether the chat's "
        "organization allows it. Call require_computers or require_screens "
        "(api/features/local_executor/organization.py) with the organization the "
        "chat is in before the computer is asked anything:\n"
        + "\n".join(f"{path}: {name}" for path, name in sorted(unasked))
    )
    stale = set(_NEED_NOT_ASK) - unasked
    assert not stale, f"Drop these from _NEED_NOT_ASK: {sorted(stale)}"


def test_the_scan_tells_a_way_that_asks_from_one_that_does_not():
    calls = _calls(
        ast.parse(
            """
async def asks(chat):
    await require_computers(chat.organization_id)
    await helper(chat)

async def helper(chat):
    async def nested():
        await machine_rpc(chat)
    await nested()

async def forgets(chat):
    await shared(chat)

async def also_asks(chat):
    await require_screens(chat.organization_id)
    await shared(chat)

async def shared(chat):
    await get_shim_manager().wait_for(chat)

async def nobody_calls(chat):
    await get_machine_presence(chat)

async def reads_the_channel(chat):
    await find_chat_channel(chat.id, chat.target, manager=chat.manager)

async def reads_whether_it_is_connected(chat):
    await chat_computer_connected(chat.id, chat.user_id, chat.target)
"""
        )
    )

    asked = {
        function: _is_asked_first(function, calls)
        for function, called in calls.items()
        if called & _WAYS
    }

    assert asked == {
        "helper": True,
        "shared": False,
        "nobody_calls": False,
        "reads_the_channel": False,
        "reads_whether_it_is_connected": False,
    }


def _is_asked_first(
    function: str,
    calls: dict[str, set[str]],
    below: frozenset[str] = frozenset(),
) -> bool:
    """Whether *function* asks, or every function that calls it does."""
    if calls[function] & _ASKING:
        return True
    below |= {function}
    callers = {
        name
        for name, called in calls.items()
        if function in called and name not in below
    }
    return bool(callers) and all(_is_asked_first(c, calls, below) for c in callers)


def _calls_by_function() -> Iterator[tuple[str, dict[str, set[str]]]]:
    for py in _iter_backend_py_files():
        path = py.relative_to(BACKEND_ROOT).as_posix()
        made_there = path.startswith(_MAKE_THEM) and path != _READS_THEM
        if made_there or py.name == "conftest.py":
            continue
        if py.name.endswith(("_test.py", "_test_support.py")):
            continue
        yield path, _calls(_parsed(py))


def _calls(module: ast.Module) -> dict[str, set[str]]:
    """What each of the module's functions and methods calls, by name, the
    functions inside it included."""
    functions = [
        node
        for body in (
            module.body,
            *(node.body for node in module.body if isinstance(node, ast.ClassDef)),
        )
        for node in body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return {
        function.name: {
            name
            for node in ast.walk(function)
            if isinstance(node, ast.Call) and (name := _called(node))
        }
        for function in functions
    }


def _called(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return call.func.id if isinstance(call.func, ast.Name) else ""
