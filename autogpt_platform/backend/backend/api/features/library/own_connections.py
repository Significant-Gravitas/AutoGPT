"""The connections of a workflow's steps, across an edit Otto makes.

Otto reads a workflow as an export has it (`Node.stripped_for_export`) and can't choose
a connection, so what it sends back has none. A connection that it wrote itself is made
up, and taken out before the save (`AgentFixer.fix_credentials`).
"""

from collections.abc import Mapping
from typing import Any, cast

from prisma.models import AgentNode

from backend.blocks import get_block_definition
from backend.data.graph import GraphModel, Node, auto_credentials_field_names
from backend.integrations.creds_manager import IntegrationCredentialsManager


async def keep_own_connections(
    graph: GraphModel,
    stored_ids: Mapping[str, str],
    user_id: str,
    organization_id: str | None,
) -> None:
    """Give each step of *graph* that has none the connection, or the file picked with
    one, that it has as it is stored, if it is *user_id*'s own in *organization_id*.
    *stored_ids* says under which id each step is stored (`reassign_ids`).

    For a graph whose connections were checked already: one that has to be reconnected
    stays too, and a run says so."""
    if not graph.nodes:
        return
    ids = [stored_ids[step.id] for step in graph.nodes]
    rows = await AgentNode.prisma().find_many(
        where={"id": {"in": ids}, "agentGraphId": graph.id}
    )
    stored = {row.id: row for row in rows}
    lost: list[tuple[Node, str, Any, str]] = []
    for step in graph.nodes:
        row = stored.get(stored_ids[step.id])
        if row is None or row.agentBlockId != step.block_id:
            continue
        values = cast(dict[str, Any], row.constantInput)
        lost += [
            (step, name, values[name], connection)
            for name, connection in _connections(step.block_id, values).items()
            if not step.input_default.get(name)
        ]
    if not lost:
        return
    store = IntegrationCredentialsManager().scoped(organization_id).store
    own = {credentials.id for credentials in await store.get_all_creds(user_id)}
    for step, name, value, connection in lost:
        if connection in own:
            step.input_default[name] = value


def _connections(block_id: str, values: dict[str, Any]) -> dict[str, str]:
    """The id of the connection that each input of a step names, or that its file was
    picked with."""
    block = get_block_definition(block_id)
    if block is None:
        return {}
    step = Node(block_id=block_id, input_default=values)
    keys = {name: "id" for name in block.input_schema.get_credentials_fields()} | {
        name: "_credentials_id" for name in auto_credentials_field_names(step)
    }
    return {
        name: value[key]
        for name, key in keys.items()
        if isinstance(value := values.get(name), dict)
        and isinstance(value.get(key), str)
    }
