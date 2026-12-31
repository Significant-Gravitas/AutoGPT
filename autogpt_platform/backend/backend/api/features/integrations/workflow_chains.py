"""The steps of a workflow and of all the workflows it runs, at any depth.

One rule: a chain counts only when it was read whole. It isn't when one of its
workflows is gone, is somebody else's that isn't in the Marketplace, is only named as
it runs, or is past what one read may load. What such a chain does is unknown, and never taken for nothing.

Every version a workflow names is read, unlike `get_sub_graphs_of_each`, which keeps
one for each workflow.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from prisma.models import AgentGraph
from prisma.types import AgentGraphWhereInput
from pydantic import BaseModel

from backend.blocks.agent import AgentExecutorBlock
from backend.data.db import prisma, query_raw_with_schema
from backend.data.graph import published_in_marketplace, sub_graph_ref

RUNS_ANOTHER = AgentExecutorBlock().id

# What one read may load: workflows, and their different steps together.
MAX_WORKFLOWS = 1_000
MAX_STEPS = 20_000

# A workflow's id and version.
Ref = tuple[str, int]


class _Workflow(BaseModel):
    owner: str | None
    organization_id: str | None
    team_id: str | None
    published: bool
    block_ids: set[str]
    runs: set[Ref]
    # One of its steps runs a workflow, and it can't be told which.
    runs_unknown: bool


async def blocks_of_chains(
    graphs: Sequence[AgentGraph], organization_id: str
) -> list[set[str] | None]:
    """For each of *graphs*, which work in the organization, the blocks in it and in
    all it runs. None for a chain that can't be read whole."""
    roots = [(graph.id, graph.version) for graph in graphs]
    read = await _read_all(roots)
    return [_blocks_of(root, read, organization_id) for root in roots]


def _blocks_of(
    ref: Ref, read: Mapping[Ref, _Workflow], organization_id: str
) -> set[str] | None:
    root = read.get(ref)
    if root is None or root.runs_unknown:
        return None
    found, reached, waiting = set(root.block_ids), {ref}, list(root.runs)
    while waiting:
        ref = waiting.pop()
        if ref in reached:
            continue
        reached.add(ref)
        child = read.get(ref)
        if (
            child is None
            or child.runs_unknown
            or not _readable_from(root, child, organization_id)
        ):
            return None
        found |= child.block_ids
        waiting.extend(child.runs)
    return found


def _readable_from(root: _Workflow, child: _Workflow, organization_id: str) -> bool:
    """Whether *child*, which the chain that begins with *root* runs in the
    organization at any depth, may be looked into there: it is in the Marketplace, or
    kept where *root* is, by the same person or by the team or organization itself."""
    return child.published or (
        child.organization_id == organization_id
        and child.owner in (None, root.owner)
        and child.team_id in (None, root.team_id)
    )


async def _read_all(roots: Iterable[Ref]) -> dict[Ref, _Workflow]:
    """*roots* and all they run, level by level. A level that would pass the bounds is
    left out, with all below it."""
    read: dict[Ref, _Workflow] = {}
    asked: set[Ref] = set()
    steps_left = MAX_STEPS
    level = set(roots)
    while level and len(asked) + len(level) <= MAX_WORKFLOWS:
        asked |= level
        steps = await _steps_of(level, at_most=steps_left)
        if steps is None:
            break
        steps_left -= len(steps)
        found = await _workflows(level, steps)
        read |= found
        level = {ref for each in found.values() for ref in each.runs} - asked
    return read


class _Step(BaseModel):
    """A block of a workflow, and the workflow it runs, if it runs one."""

    ref: Ref
    block_id: str
    runs: Ref | None
    runs_unknown: bool


async def _steps_of(refs: Iterable[Ref], at_most: int) -> list[_Step] | None:
    """The different steps of *refs*; None when there are more than *at_most*."""
    refs = list(refs)
    rows = await query_raw_with_schema(
        _STEPS_QUERY,
        [graph_id for graph_id, _ in refs],
        [version for _, version in refs],
        RUNS_ANOTHER,
        at_most + 1,
    )
    if len(rows) > at_most:
        return None
    return [_step(row) for row in rows]


def _step(row: dict[str, Any]) -> _Step:
    runs = None if row["linked"] else sub_graph_ref(row)
    return _Step(
        ref=(row["id"], row["version"]),
        block_id=row["block_id"],
        runs=runs,
        # One that names no workflow runs none: it fails, and says why.
        runs_unknown=row["linked"] or (runs is None and bool(row["graph_id"])),
    )


# Only what names the workflow a step runs is read of the step's input, which can be
# large. A link into it decides as the workflow runs.
_STEPS_QUERY = """
SELECT DISTINCT n."agentGraphId" AS "id", n."agentGraphVersion" AS "version",
       n."agentBlockId" AS "block_id",
       CASE WHEN n."agentBlockId" = $3 THEN n."constantInput"->>'graph_id' END
           AS "graph_id",
       CASE WHEN n."agentBlockId" = $3 THEN n."constantInput"->>'graph_version' END
           AS "graph_version",
       n."agentBlockId" = $3 AND EXISTS (
           SELECT 1 FROM {schema_prefix}"AgentNodeLink" l
            WHERE l."agentNodeSinkId" = n."id"
              AND l."sinkName" IN ('graph_id', 'graph_version')
       ) AS "linked"
  FROM {schema_prefix}"AgentNode" n
  JOIN unnest($1::text[], $2::int[]) AS r("id", "version")
    ON n."agentGraphId" = r."id" AND n."agentGraphVersion" = r."version"
 LIMIT $4
"""


async def _workflows(
    refs: Iterable[Ref], steps: Sequence[_Step]
) -> dict[Ref, _Workflow]:
    """Those of *refs* that exist, with *steps* sorted into them."""
    block_ids: defaultdict[Ref, set[str]] = defaultdict(set)
    runs: defaultdict[Ref, set[Ref]] = defaultdict(set)
    runs_unknown = {step.ref for step in steps if step.runs_unknown}
    for step in steps:
        block_ids[step.ref].add(step.block_id)
        if step.runs:
            runs[step.ref].add(step.runs)
    named: list[AgentGraphWhereInput] = [
        {"id": graph_id, "version": version} for graph_id, version in refs
    ]
    rows = await prisma.agentgraph.find_many(where={"OR": named})
    found = {(row.id, row.version): row for row in rows}
    published = await published_in_marketplace(found)
    return {
        ref: _Workflow(
            owner=row.userId,
            organization_id=row.organizationId,
            team_id=row.teamId,
            published=ref in published,
            block_ids=block_ids[ref],
            runs=runs[ref],
            runs_unknown=ref in runs_unknown,
        )
        for ref, row in found.items()
    }
