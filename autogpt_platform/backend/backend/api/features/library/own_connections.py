"""The connections of a workflow's steps, across an edit Otto makes.

Otto reads a workflow as an export has it (`Node.stripped_for_export`) and can't choose
a connection, so what it sends back has none. One that it wrote itself into the input
`credentials` is made up, and taken out before the save (`AgentFixer.fix_credentials`).
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from prisma.models import AgentNode
from pydantic import BaseModel

from backend.blocks import get_block_definition
from backend.blocks.agent import AgentExecutorBlock
from backend.data.dynamic_fields import sanitize_pin_name
from backend.data.graph import (
    GraphModel,
    Link,
    Node,
    NodeModel,
    auto_credentials_field_names,
    selected_discriminator_value,
)
from backend.data.model import Credentials, CredentialsType
from backend.integrations.credentials_store import provider_matches
from backend.integrations.creds_manager import IntegrationCredentialsManager

# Of a login that isn't for one service: it goes to the server that the step names.
_FOR_ANY_SERVER: tuple[CredentialsType, ...] = ("user_password", "host_scoped")


class LeftOut(BaseModel):
    """An input of a step, and its value as it is stored."""

    step_id: str
    name: str
    value: dict[str, Any]


class _Steps(BaseModel):
    """Those of a workflow, each under the id it is stored under."""

    by_id: dict[str, Node]
    feeding: dict[str, set[tuple[str, str, str]]]
    """What the inputs of each take over links: the input, and the step and the output
    that it is from."""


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
    # As Otto read them, for what is compared.
    read = [NodeModel.from_db(row) for row in rows]
    stored = _Steps(
        by_id={step.id: step for step in read},
        feeding=_feeding((link for step in read for link in step.input_links), {}),
    )
    sent = _Steps(
        by_id={stored_ids[step.id]: step for step in graph.nodes},
        feeding=_feeding(graph.links, stored_ids),
    )
    left_out: list[tuple[LeftOut, str]] = []
    for step in graph.nodes:
        was = stored.by_id.get(stored_ids[step.id])
        if was is None or was.block_id != step.block_id:
            continue
        left_out += [
            (
                LeftOut(step_id=step.id, name=name, value=was.input_default[name]),
                connection,
            )
            for name, connection in _connections(was).items()
            if not step.input_default.get(name)
        ]
    if not left_out:
        return []
    store = IntegrationCredentialsManager().scoped(organization_id).store
    own = {each.id: each for each in await store.get_all_creds(user_id)}
    return [
        each
        for each, connection in left_out
        if connection in own
        and _still_fits(
            own[connection], each.name, stored_ids[each.step_id], sent, stored
        )
    ]


def put_back(graph: GraphModel, left_out: list[LeftOut]) -> None:
    """Once the save has checked the connections (`own_connections_left_out`)."""
    steps = {step.id: step for step in graph.nodes}
    for each in left_out:
        steps[each.step_id].input_default[each.name] = each.value


def _feeding(
    links: Iterable[Link], stored_ids: Mapping[str, str]
) -> dict[str, set[tuple[str, str, str]]]:
    feeding: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for link in links:
        sink, source = (stored_ids.get(id, id) for id in (link.sink_id, link.source_id))
        feeding[sink].add((link.sink_name, source, link.source_name))
    return feeding


def _still_fits(
    connection: Credentials, name: str, step_id: str, sent: _Steps, stored: _Steps
) -> bool:
    """Whether the input *name* of a step still is for the service that *connection* is
    for. A key for one must not be sent to another. Another input can decide which it is
    (its discriminator), such as the model or the address. A login for any server stays
    only in a step that nothing of changed: each block has its own way to name one."""
    if connection.type in _FOR_ANY_SERVER:
        return _as_stored({step_id}, sent, stored)
    step = sent.by_id[step_id]
    field = step.block.input_schema.get_credentials_fields_info().get(name)
    if field is None or field.is_auto_credential or not field.discriminator:
        return True
    decides = sanitize_pin_name(field.discriminator)
    links, before = (
        {
            link
            for link in steps.feeding.get(step_id, set())
            if sanitize_pin_name(link[0]) == decides
        }
        for steps in (sent, stored)
    )
    if links or before:
        # What comes over a link is known only as it runs. It is the same if what it
        # comes from is.
        return links == before and _as_stored(
            {source for _, source, _ in links}, sent, stored
        )
    try:
        value = selected_discriminator_value(step, field)
        if value == selected_discriminator_value(stored.by_id[step_id], field):
            return True
        if not field.discriminator_mapping:
            return False
        now = field.discriminate(value)
    except (TypeError, ValueError):
        # One that there is none of, or that runs without a key.
        return False
    return connection.type in now.supported_types and any(
        provider_matches(connection.provider, provider) for provider in now.provider
    )


def _as_stored(ids: set[str], sent: _Steps, stored: _Steps) -> bool:
    """Whether the steps *ids* are as they are stored, and so is all that feeds them,
    however far up."""
    seen = set[str]()
    while ahead := ids - seen:
        for id in ahead:
            step, was = sent.by_id.get(id), stored.by_id.get(id)
            if step is None or was is None or step.block_id != was.block_id:
                return False
            links = sent.feeding.get(id, set())
            if links != stored.feeding.get(id, set()):
                return False
            if _values(step) != _values(was.stripped_for_export()):
                return False
            ids = ids | {source for _, source, _ in links}
        seen |= ahead
    return True


def _values(step: Node) -> dict[str, Any]:
    """Without the owner's id, which a save writes into a step that runs a workflow."""
    if step.block_id != AgentExecutorBlock().id:
        return step.input_default
    return {
        name: each for name, each in step.input_default.items() if name != "user_id"
    }


def _connections(step: Node) -> dict[str, str]:
    """The id of the connection that each input of a step names, or that its file was
    picked with."""
    block = get_block_definition(step.block_id)
    if block is None:
        return {}
    keys = {name: "id" for name in block.input_schema.get_credentials_fields()} | {
        name: "_credentials_id" for name in auto_credentials_field_names(step)
    }
    return {
        name: value[key]
        for name, key in keys.items()
        if isinstance(value := step.input_default.get(name), dict)
        and isinstance(value.get(key), str)
    }
