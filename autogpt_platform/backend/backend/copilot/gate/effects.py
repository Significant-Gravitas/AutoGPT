"""What a block or a workflow run would do, for the gate to decide on.

``None`` is the answer whenever the effect cannot be read — an undeclared
block, an input another node supplies, a sub-graph that is not there — and
every caller treats it as EXTERNAL.
"""

from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, NamedTuple

from backend.blocks._base import Block, BlockEffect, BlockType

if TYPE_CHECKING:
    from backend.data.graph import BaseGraph, GraphModel

BlockInputs = dict[str, Any]


class Step(NamedTuple):
    """A node that does something itself, and what."""

    block: Block
    inputs: BlockInputs
    # The names of the inputs that another node supplies at run time.
    linked: frozenset[str]
    # None where nobody can read it.
    effect: BlockEffect | None


class Resolved(NamedTuple):
    effect: BlockEffect | None
    # The block that decided it: the worst node, or the one nobody can read.
    decided_by: Block | None = None
    # A node nobody can read.
    unreadable: Block | None = None


def block_effect(
    block: Block, inputs: BlockInputs, linked_inputs: Iterable[str] = ()
) -> BlockEffect | None:
    """``linked_inputs`` are the input names another node supplies at run time."""
    if block.block_type in _STRUCTURAL:
        return _STRUCTURAL[block.block_type]
    resolve = _INPUT_DECIDED.get(type(block).__name__)
    if resolve is not None:
        return resolve(inputs, frozenset(linked_inputs))
    return block.effect


def steps(graph: "GraphModel") -> Iterator[Step]:
    """Every node of a graph and its sub-graphs, but the ones that only run a sub-graph:
    its nodes count where it is walked itself. One whose sub-graph is not there, or only
    in another version, is a step that nobody can read."""
    graphs: list["BaseGraph"] = [graph, *graph.sub_graphs]
    present = {(g.id, version) for g in graphs for version in (g.version, None)}
    for each in graphs:
        linked = _linked_input_names(each)
        for node in each.nodes:
            block, inputs = node.block, node.input_default
            names = linked.get(node.id, frozenset())
            if block.block_type is not BlockType.AGENT:
                effect = block_effect(block, inputs, names)
                yield Step(block, inputs, names, effect)
                continue
            runs = inputs.get("graph_id"), inputs.get("graph_version")
            if runs not in present or names & {"graph_id", "graph_version"}:
                yield Step(block, inputs, names, None)


def graph_effect(graph: "GraphModel") -> Resolved:
    """The worst effect of any node across a graph and its sub-graphs.

    A write iterated N times is still a write, so the loop structure is
    irrelevant; one node nobody can read makes the whole run unreadable.
    """
    worst = Resolved(BlockEffect.NONE)
    unreadable: Block | None = None
    for step in steps(graph):
        if step.effect is None:
            unreadable = unreadable or step.block
        elif RANK[step.effect] > RANK[worst.effect or BlockEffect.NONE]:
            worst = Resolved(step.effect, step.block)
    if unreadable is None:
        return worst
    return Resolved(None, unreadable, unreadable)


RANK = {effect: rank for rank, effect in enumerate(BlockEffect)}


# Input, output, note and human-in-the-loop nodes do nothing; a trigger receives.
# A nested workflow (AGENT) is resolved through its sub-graph instead.
_STRUCTURAL: dict[BlockType, BlockEffect] = {
    BlockType.INPUT: BlockEffect.NONE,
    BlockType.OUTPUT: BlockEffect.NONE,
    BlockType.NOTE: BlockEffect.NONE,
    BlockType.HUMAN_IN_THE_LOOP: BlockEffect.NONE,
    BlockType.WEBHOOK: BlockEffect.READ,
    BlockType.WEBHOOK_MANUAL: BlockEffect.READ,
}
STRUCTURAL_TYPES = frozenset(_STRUCTURAL) | {BlockType.AGENT}

# Exfiltration by GET stays possible, the same accepted limit ``web_fetch``
# carries; the fix is egress control, not a narrower method list.
_SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def http_method(inputs: BlockInputs) -> str | None:
    """A web request's; None where it can't be read."""
    method = inputs.get("method", "POST")  # SendWebRequestBlock.Input default
    name = getattr(method, "value", method)
    return name.upper() if isinstance(name, str) else None


def _web_request_effect(
    inputs: BlockInputs, linked: frozenset[str]
) -> BlockEffect | None:
    method = None if "method" in linked else http_method(inputs)
    if method is None:
        return None
    if method in _SAFE_HTTP_METHODS:
        return BlockEffect.READ
    return BlockEffect.EXTERNAL


def _sql_query_effect(
    inputs: BlockInputs, linked: frozenset[str]
) -> BlockEffect | None:
    if "read_only" in linked:
        return None
    read_only = inputs.get("read_only", True)  # SQLQueryBlock.Input default
    if not isinstance(read_only, bool):
        return None
    return BlockEffect.READ if read_only else BlockEffect.EXTERNAL


def _zendesk_update_effect(
    inputs: BlockInputs, linked: frozenset[str]
) -> BlockEffect | None:
    """Solving a ticket can email its requester through the account's
    triggers; a priority, assignee or other status change stays inside the
    team. A status another node supplies may be "solved"."""
    if "status" in linked:
        return BlockEffect.EXTERNAL
    status = inputs.get("status")  # ZendeskUpdateTicketBlock.Input default: None
    if status is None:
        return BlockEffect.EXTERNAL_JUDGED
    if not isinstance(status, str):
        return BlockEffect.EXTERNAL
    return BlockEffect.EXTERNAL if status == "solved" else BlockEffect.EXTERNAL_JUDGED


WEB_REQUESTS = frozenset({"SendWebRequestBlock", "SendAuthenticatedWebRequestBlock"})
SQL_QUERY = "SQLQueryBlock"
_INPUT_DECIDED: dict[
    str, Callable[[BlockInputs, frozenset[str]], BlockEffect | None]
] = {
    **{name: _web_request_effect for name in WEB_REQUESTS},
    SQL_QUERY: _sql_query_effect,
    "ZendeskUpdateTicketBlock": _zendesk_update_effect,
}

# Unreadable by construction: what they do lives in code the caller supplies,
# on a remote server, or in another model's choices. The input-decided blocks
# are here too because a declaration on them would bypass their input.
UNREADABLE_BLOCKS = frozenset(
    {
        "AtomCodeBlock",
        "AutoPilotBlock",
        "BlockInstallationBlock",
        "ClaudeCodeBlock",
        "CodeGenerationBlock",
        "ExecuteCodeBlock",
        "ExecuteCodeStepBlock",
        "InstantiateCodeSandboxBlock",
        "MCPToolBlock",
        "OrchestratorBlock",
        *_INPUT_DECIDED,
    }
)


# Unreadable blocks whose effect is the code the call itself carries: the
# supervisor reads that code, as it reads a bash_exec command. Add a block here
# only when everything it does is in its own input.
JUDGED_BLOCKS = frozenset(
    {
        "ClaudeCodeBlock",
        "ExecuteCodeBlock",
        "ExecuteCodeStepBlock",
        "InstantiateCodeSandboxBlock",
    }
)


def _linked_input_names(graph: "BaseGraph") -> dict[str, frozenset[str]]:
    by_node: dict[str, set[str]] = {}
    for link in graph.links:
        by_node.setdefault(link.sink_id, set()).add(link.sink_name)
    return {node_id: frozenset(names) for node_id, names in by_node.items()}
