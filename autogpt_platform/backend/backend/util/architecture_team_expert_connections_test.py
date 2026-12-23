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

# Asks `turn_connections`, so it reads a team's expert's or the person's own.
_BY_WHO_ACTS = {
    "blocks/mcp/helpers.py",
    "copilot/capabilities/resolve.py",
    "copilot/integration_creds.py",
    "copilot/tools/helpers.py",
    "copilot/tools/utils.py",
    "executor/run_credentials.py",
    "executor/utils.py",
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
    "integrations/credentials_store.py",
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
    "data/shared_credential_access.py",
    "data/shared_credentials.py",
    "data/team_expert_connections.py",
    # Everybody's: the person's store, erasure, a data step and a key rotation.
    "cli/rotate_key.py",
    "data/org_migration.py",
    "data/user.py",
}


def test_every_reader_of_connections_says_what_a_teams_expert_gets():
    opens, asks = set[str](), set[str]()
    for path, tree in _modules():
        names = _names(tree)
        if _ASKS_WHOSE in names:
            asks.add(path)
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


def _modules():
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT)
        if not _is_test_file(rel) and "_test_data" not in rel.name:
            yield rel.as_posix(), _parsed(py)


def _names(tree: ast.Module) -> set[str]:
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
