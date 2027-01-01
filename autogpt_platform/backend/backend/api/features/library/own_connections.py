"""The connections of a workflow's steps, across an edit Otto makes.

Otto reads a workflow as an export has it (`Node.stripped_for_export`) and can't choose
a connection, so what it sends back has none. One that it wrote itself into the input
`credentials` is made up, and taken out before the save (`AgentFixer.fix_credentials`).
"""

from collections.abc import Mapping
from typing import Any, cast

from prisma.models import AgentNode
from pydantic import BaseModel

from backend.blocks import get_block_definition
from backend.data.graph import GraphModel, Node, auto_credentials_field_names
from backend.integrations.creds_manager import IntegrationCredentialsManager


class LeftOut(BaseModel):
    """An input of a step, and its value as it is stored."""

    step_id: str
    name: str
    value: dict[str, Any]


async def own_connections_left_out(
    graph: GraphModel,
    stored_ids: Mapping[str, str],
    user_id: str,
    organization_id: str | None,
) -> list[LeftOut]:
    """What each step of *graph* that was sent without its connection, or without the
    file picked with one, has as it is stored, if the connection is *user_id*'s own in
    *organization_id*. *stored_ids* says under which id each step is stored
    (`reassign_ids`). Only the workflow's own steps: Otto sends none of the workflows
    that run inside it, and their steps stay as they are.

    Read before the connections are checked, which can empty what was sent, and put
    back after: one that has to be reconnected stays too, and a run says so."""
    if not graph.nodes:
        return []
    ids = [stored_ids[step.id] for step in graph.nodes]
    rows = await AgentNode.prisma().find_many(
        where={"id": {"in": ids}, "agentGraphId": graph.id}
    )
    stored = {row.id: row for row in rows}
    left_out: list[tuple[str, LeftOut]] = []
    for step in graph.nodes:
        row = stored.get(stored_ids[step.id])
        if row is None or row.agentBlockId != step.block_id:
            continue
        values = cast(dict[str, Any], row.constantInput)
        left_out += [
            (connection, LeftOut(step_id=step.id, name=name, value=values[name]))
            for name, connection in _connections(step.block_id, values).items()
            if not step.input_default.get(name)
        ]
    if not left_out:
        return []
    store = IntegrationCredentialsManager().scoped(organization_id).store
    own = {credentials.id for credentials in await store.get_all_creds(user_id)}
    return [each for connection, each in left_out if connection in own]


def put_back(graph: GraphModel, left_out: list[LeftOut]) -> None:
    steps = {step.id: step for step in graph.nodes}
    for each in left_out:
        steps[each.step_id].input_default[each.name] = each.value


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
