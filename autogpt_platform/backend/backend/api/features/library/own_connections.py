"""The connections of a workflow's steps, across an edit Otto makes.

Otto reads a workflow as an export has it (`Node.stripped_for_export`) and can't choose
a connection, so what it sends back has none. One that it wrote itself into the input
`credentials` is made up, and taken out before the save (`AgentFixer.fix_credentials`).
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any, cast

from prisma.models import AgentNode
from pydantic import BaseModel

from backend.blocks import get_block_definition
from backend.data.dynamic_fields import sanitize_pin_name
from backend.data.graph import (
    GraphModel,
    Link,
    Node,
    auto_credentials_field_names,
    selected_discriminator_value,
)
from backend.data.model import Credentials
from backend.integrations.credentials_store import provider_matches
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
    *organization_id* and still fits the step as it was sent. *stored_ids* says under
    which id each step is stored (`reassign_ids`). Only the workflow's own steps: Otto
    sends none of the workflows that run inside it, and their steps stay as they are.

    Read before the connections are checked, which can empty what was sent, and put
    back after: one that has to be reconnected stays too, and a run says so."""
    if not graph.nodes:
        return []
    ids = [stored_ids[step.id] for step in graph.nodes]
    rows = await AgentNode.prisma().find_many(
        where={"id": {"in": ids}, "agentGraphId": graph.id}, include={"Input": True}
    )
    stored = {row.id: row for row in rows}
    left_out: list[tuple[Node, AgentNode, LeftOut, str]] = []
    for step in graph.nodes:
        row = stored.get(stored_ids[step.id])
        if row is None or row.agentBlockId != step.block_id:
            continue
        values = cast(dict[str, Any], row.constantInput)
        left_out += [
            (
                step,
                row,
                LeftOut(step_id=step.id, name=name, value=values[name]),
                connection,
            )
            for name, connection in _connections(step.block_id, values).items()
            if not step.input_default.get(name)
        ]
    if not left_out:
        return []
    store = IntegrationCredentialsManager().scoped(organization_id).store
    own = {each.id: each for each in await store.get_all_creds(user_id)}
    return [
        each
        for step, row, each, connection in left_out
        if connection in own
        and _still_fits(
            own[connection],
            each.name,
            step,
            _feeding(step.id, graph.links, stored_ids),
            Node(
                block_id=row.agentBlockId,
                input_default=cast(dict[str, Any], row.constantInput),
            ),
            _feeding(row.id, [Link.from_db(link) for link in row.Input or []], {}),
        )
    ]


def put_back(graph: GraphModel, left_out: list[LeftOut]) -> None:
    """Once the save has checked the connections (`own_connections_left_out`)."""
    steps = {step.id: step for step in graph.nodes}
    for each in left_out:
        steps[each.step_id].input_default[each.name] = each.value


# What feeds the inputs of a step: for each, the steps and which of their outputs.
_Feeding = dict[str, set[tuple[str, str]]]


def _feeding(
    step_id: str, links: Iterable[Link], stored_ids: Mapping[str, str]
) -> _Feeding:
    feeding: _Feeding = defaultdict(set)
    for link in links:
        if link.sink_id == step_id:
            source = stored_ids.get(link.source_id, link.source_id)
            feeding[sanitize_pin_name(link.sink_name)].add((source, link.source_name))
    return feeding


def _still_fits(
    connection: Credentials,
    name: str,
    step: Node,
    feeding: _Feeding,
    stored: Node,
    fed: _Feeding,
) -> bool:
    """Whether the input *name* of *step* still is for the service that *connection* is
    for. Another input can decide that (its discriminator), such as the model or the
    address, and a key for one service must not be sent to another."""
    field = step.block.input_schema.get_credentials_fields_info().get(name)
    if field is None or field.is_auto_credential or not field.discriminator:
        return True
    decides = sanitize_pin_name(field.discriminator)
    if feeding.get(decides) or fed.get(decides):
        # What comes over a link is known only as it runs.
        return feeding.get(decides) == fed.get(decides)
    value = selected_discriminator_value(step, field)
    if value == selected_discriminator_value(stored, field):
        return True
    if not field.discriminator_mapping:
        return False
    try:
        now = field.discriminate(value)
    except (TypeError, ValueError):
        # One that there is none of, or that runs without a key.
        return False
    return connection.type in now.supported_types and any(
        provider_matches(connection.provider, provider) for provider in now.provider
    )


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
