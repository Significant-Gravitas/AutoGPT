"""Label the facts that came only from the assistant's own replies.

Until #16560 a chat turn also saved the start of the assistant's reply as a
``finding_<session>`` episode, and graphiti extracted facts from it like from
anything the user said. Those facts carry no status or source of their own,
so recall shows them as plain facts and the assistant later credits its own
advice to the user. This script stamps every live fact whose source episodes
are all ``finding_`` episodes with ``status='tentative'``,
``source_kind='assistant_derived'`` and ``derived_from='finding'``, so recall
shows it as an unconfirmed inference (``recall_render.render``), and it stays
one until the user states it: the marker keeps a recall from ratifying it and
the ratification sweep from retiring it (``dream.ratification``). A fact with any other source episode,
a chat turn or a stored memory, is left as it is, and so is a fact whose
source episode no longer exists: nothing proves it came from a finding.

It labels rather than retires: the facts may be right, and the user saying
one in a later turn promotes it (``ingest._promote_restated``). Retiring them
later, if wanted, is one query on the marker.

It walks every memory graph on the FalkorDB server, account (``user_*``) and
expert (``expert_*``) graphs alike, and is idempotent: a labelled fact no
longer matches. Dry run by default: it only counts. Pass ``--apply`` to
write. With ``--apply`` each graph is labelled holding its write lock
(``scope_lock.py``), from the read to the last write, so an ingestion running
meanwhile cannot merge a user's episode into a fact between the two. A graph
whose lock is busy past ``BACKFILL_LOCK_WAIT_SECONDS`` is skipped with nothing
written; a graph that raises is counted failed. Either makes the script exit
1: run it again to pick those graphs up.

Usage:

    poetry run python -m \\
        backend.copilot.graphiti.migrations.label_finding_facts [--apply]

Pass ``--graph <name>`` to handle one graph (a canary).
"""

import argparse
import asyncio
import logging
import sys

from pydantic import BaseModel

from backend.copilot.graphiti.falkordb_driver import (
    AutoGPTFalkorDriver,
    open_graph_driver,
)
from backend.copilot.graphiti.graphs import list_graph_names
from backend.copilot.graphiti.memory_model import (
    DERIVED_FROM_FINDING,
    MemoryStatus,
    SourceKind,
)
from backend.copilot.graphiti.recall import (
    awaits_the_user_predicate,
    live_fact_predicate,
)
from backend.copilot.graphiti.scope_lock import LockState, graph_write_lock

from .backfill_legacy_forgets import BACKFILL_LOCK_WAIT_SECONDS, MEMORY_GRAPH_PREFIXES
from .backfill_pages import pages, write_rows

logger = logging.getLogger(__name__)

# The episode name ingestion gave the assistant's reply (``hidden_sessions``).
FINDING_EPISODE_PREFIX = "finding_"


class FindingFacts(BaseModel):
    """Facts found (with ``--apply``, labelled), and the graphs to run again:
    ``busy`` (write lock not taken, nothing written) and ``failed``."""

    facts: int = 0
    graphs: int = 0
    busy: int = 0
    failed: int = 0


async def label_graph(driver: AutoGPTFalkorDriver, *, apply: bool) -> FindingFacts:
    """Count one graph's finding-only facts and, with ``apply``, label them
    holding the graph's write lock; ``busy``, with nothing written, when the
    lock cannot be taken."""
    if not apply:
        return _found(await pages(driver, FINDING_ONLY_FACTS_QUERY))
    graph, wait = driver.graph_name, BACKFILL_LOCK_WAIT_SECONDS
    async with graph_write_lock(graph, wait_seconds=wait) as lock:
        if lock is not LockState.HELD:
            logger.warning(f"Skipped graph {graph[:20]}: write lock {lock.value}")
            return FindingFacts(busy=1)
        facts = await pages(driver, FINDING_ONLY_FACTS_QUERY)
        await write_rows(
            driver, LABEL_FACTS_QUERY, [{"uuid": f["uuid"]} for f in facts]
        )
        return _found(facts)


async def label_all_graphs(*, apply: bool, graph: str | None = None) -> FindingFacts:
    """Label every memory graph on the server, or just ``graph``; a graph
    that is busy or fails is logged, skipped and counted."""
    names = [graph] if graph else await _memory_graph_names()
    totals = FindingFacts()
    for name in names:
        driver = open_graph_driver(name)
        try:
            found = await label_graph(driver, apply=apply)
        except Exception:
            logger.warning(f"Labelling failed for graph {name[:20]}", exc_info=True)
            totals.failed += 1
            continue
        finally:
            await driver.close()
        if found.facts:
            logger.info(f"{name[:20]}: {found.facts} finding-only facts")
        totals.facts += found.facts
        totals.graphs += found.graphs
        totals.busy += found.busy
    return totals


def _found(facts: list[dict]) -> FindingFacts:
    return FindingFacts(facts=len(facts), graphs=1 if facts else 0)


async def _memory_graph_names() -> list[str]:
    names = await list_graph_names()
    return sorted(name for name in names if name.startswith(MEMORY_GRAPH_PREFIXES))


_LIVE = live_fact_predicate("e")
_TENTATIVE = MemoryStatus.tentative.value
_ASSISTANT = SourceKind.assistant_derived.value

# A live fact not yet labelled, every one of whose source episodes exists and
# is a finding: as many distinct findings as it lists sources (a source listed
# twice leaves it alone). Reads only and pages by uuid, so a dry run never
# writes (nor creates) a graph.
FINDING_ONLY_FACTS_QUERY = f"""
MATCH ()-[e:RELATES_TO]->()
WHERE e.uuid > $after AND {_LIVE}
  AND size(coalesce(e.episodes, [])) > 0
  AND NOT {awaits_the_user_predicate("e")}
OPTIONAL MATCH (ep:Episodic)
WHERE ep.uuid IN e.episodes AND ep.name STARTS WITH '{FINDING_EPISODE_PREFIX}'
WITH e, count(DISTINCT ep) AS findings
WHERE findings = size(e.episodes)
RETURN e.uuid AS uuid
ORDER BY uuid
LIMIT $limit
"""

# Only a fact still live: a forget is never overwritten.
LABEL_FACTS_QUERY = f"""
UNWIND $rows AS row
MATCH ()-[e:RELATES_TO {{uuid: row.uuid}}]->()
WHERE {_LIVE}
SET e.status = '{_TENTATIVE}', e.source_kind = '{_ASSISTANT}',
    e.derived_from = '{DERIVED_FROM_FINDING}'
"""


async def main(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    totals = await label_all_graphs(apply=args.apply, graph=args.graph)
    verb = "labelled" if args.apply else "would label (dry run)"
    print(f"{verb} {totals.facts} finding-only facts in {totals.graphs} graphs")
    if not (totals.busy or totals.failed):
        return 0
    print(f"skipped {totals.busy} busy and {totals.failed} failed graphs: run again")
    return 1


def parser() -> argparse.ArgumentParser:
    """The command line: a dry run unless ``--apply``."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--apply", action="store_true", help="Write, under each lock.")
    cli.add_argument("--graph", help="Label one graph instead of all of them.")
    return cli


if __name__ == "__main__":
    sys.exit(asyncio.run(main(parser().parse_args())))
