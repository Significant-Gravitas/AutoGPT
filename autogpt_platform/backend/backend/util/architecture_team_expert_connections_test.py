import ast

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _is_test_file,
    _iter_backend_py_files,
    _parsed,
)

# ---------------------------------------------------------------------------
# Rule: code that reads connections says what a team's expert gets there
# ---------------------------------------------------------------------------
#
# Motivation: a team's expert uses the connections its team gave it, never those
# of whoever talks to it. `turn_connections` (integrations/expert_connections.py)
# answers with the right ones. Everything else opens a person's own store, which
# refuses while a team's expert acts, so a new caller that should have asked
# `turn_connections` fails at run time. This list makes it fail here first.

_OPENS_A_STORE = {
    "IntegrationCredentialsManager",
    "IntegrationCredentialsStore",
    "get_integration_credentials_store",
}
_ASKS_WHOSE = "turn_connections"

# Asks `turn_connections`, so it reads a team's expert's or the person's own. How
# often it also opens a person's own store by itself, and why it may.
_BY_WHO_ACTS = {
    # Forgets a login its server refused. A team's is left alone before it.
    "blocks/mcp/helpers.py": 1,
    "copilot/capabilities/resolve.py": 0,
    # The person's manager the module holds, which `turn_connections` swaps. The
    # person's GitHub profile reads it too, once a team's was answered.
    "copilot/integration_creds.py": 1,
    "copilot/tools/helpers.py": 0,
    # After a team's expert was answered with what it was given.
    "copilot/tools/utils.py": 1,
    "executor/run_credentials.py": 0,
    "executor/utils.py": 1,
}
# Reads only a person's own, and why no team's expert needs it there.
_PERSONS_ONLY = {
    # A person's own request, with no expert at work.
    "api/external/v1/integrations.py",
    "api/external/v2/integrations/helpers.py",
    "api/features/anthropic_relay/routes.py",
    "api/features/chat/routes.py",
    "api/features/integrations/airtable.py",
    "api/features/integrations/codex.py",
    "api/features/integrations/router.py",
    "api/features/library/db.py",
    # What Otto saves: a team's expert has no tool that changes a workflow.
    "api/features/library/own_connections.py",
    "api/features/mcp/routes.py",
    "integrations/inbox_discovery/service.py",
    # What a person's own expert was given. A team's is answered before it.
    "api/features/experts/credentials.py",
    # The model a chat runs on: a team's expert runs on the platform's.
    "copilot/executor/processor.py",
    "copilot/transports.py",
    "integrations/codex/login.py",
    "integrations/codex/transport.py",
    # Names a connection on a card once it isn't a team's.
    "copilot/gate/references.py",
    # A posting profile is made for a person. Refused for a team's expert.
    "copilot/tools/ayrshare_managed.py",
    "integrations/managed_credentials.py",
    "integrations/managed_providers/agentmail.py",
    "integrations/managed_providers/ayrshare.py",
    # Triggers of a person's own workflows.
    "integrations/webhooks/graph_lifecycle_hooks.py",
    "integrations/webhooks/utils.py",
    # Holds the person's manager, which `read_run_credentials` swaps.
    "executor/auto_credentials.py",
    "executor/manager.py",
    # Everybody's, outside any turn.
    "data/user.py",
    "executor/scheduler.py",
    # The stores themselves.
    "integrations/creds_manager.py",
    "integrations/expert_connections.py",
    "integrations/shared_credentials_store.py",
    "sdk/registry.py",
    "util/clients.py",
}
# Reads the rows themselves, below every store and so below its refusal.
_READS_ROWS = {
    # A team's and an organization's.
    "api/features/orgs/team_db.py",
    # What a box was given, whoever has it now, only to remove it from answers.
    "data/last_saved_tokens.py",
    "data/shared_credential_access.py",
    "data/shared_credentials.py",
    "data/team_expert_connections.py",
    # Everybody's: the person's store, erasure, a data step and a key rotation.
    "cli/rotate_key.py",
    "data/org_migration.py",
    "data/user.py",
    # Asks for none itself: it reads the ones the files here hand it.
    "data/saved_credentials.py",
}


def test_every_reader_of_connections_says_what_a_teams_expert_gets():
    opens, asks = set[str](), dict[str, int]()
    for path, tree in _modules():
        names = _names(tree)
        if _ASKS_WHOSE in names:
            asks[path] = _opened_by_itself(tree)
        elif names & _OPENS_A_STORE:
            opens.add(path)
    assert asks == _BY_WHO_ACTS
    assert opens == _PERSONS_ONLY, (
        "Code that opens a connection store changed. In a chat, a tool or a run, "
        "use turn_connections() from backend/integrations/expert_connections.py. "
        "List it in _PERSONS_ONLY only if no team's expert gets there, and say "
        "why.\n"
        f"  new: {sorted(opens - _PERSONS_ONLY)}\n"
        f"  gone: {sorted(_PERSONS_ONLY - opens)}"
    )


def test_only_the_store_layer_reads_connection_rows():
    found = {
        path
        for path, tree in _modules()
        if any(
            isinstance(node, ast.Attribute)
            and node.attr.lower() == "integrationcredential"
            for node in ast.walk(tree)
        )
        or "IntegrationCredential" in _names(tree)
    }
    assert (
        found == _READS_ROWS
    ), f"new: {sorted(found - _READS_ROWS)}, gone: {sorted(_READS_ROWS - found)}"


def _opened_by_itself(tree: ast.AST) -> int:
    """How many calls open a person's store other than to hand it to
    `turn_connections`."""
    named = {
        alias.asname: alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.asname
    }
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    called = {id(call): _called(call, named) for call in calls}
    handed = {
        id(arg)
        for call in calls
        if called[id(call)] == _ASKS_WHOSE
        for arg in call.args
    }
    return sum(
        called[id(call)] in _OPENS_A_STORE and id(call) not in handed for call in calls
    )


def _called(call: ast.Call, named: dict[str, str]) -> str | None:
    if isinstance(call.func, ast.Name):
        return named.get(call.func.id, call.func.id)
    return call.func.attr if isinstance(call.func, ast.Attribute) else None


def test_a_store_is_seen_whatever_the_module_calls_it():
    for opening in (
        "from m import IntegrationCredentialsManager\nIntegrationCredentialsManager()",
        "from m import IntegrationCredentialsManager as M\nM()",
        "import m\nm.IntegrationCredentialsManager()",
    ):
        assert _names(ast.parse(opening)) & _OPENS_A_STORE, opening
        assert _opened_by_itself(ast.parse(opening)) == 1, opening


def _modules():
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT)
        if not _is_test_file(rel) and "_test_data" not in rel.name:
            yield rel.as_posix(), _parsed(py)


def _names(tree: ast.Module) -> set[str]:
    """What the module names, by itself, as a module's attribute or in an import,
    whatever it calls it there."""
    names = set[str]()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            names.update(alias.name for alias in node.names)
    return names
