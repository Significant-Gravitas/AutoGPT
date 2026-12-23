"""Which workflows "someone outside the organization uses" is decided in three
places: account erasure's rule for a leaving member
(`shared_agents._LEAVING_MEMBER_GRAPHS_OTHERS_USE`), the clean-up migration's
(20261222120000_fill_rows_the_rollout_left, `gone_workflow_in_use`) and the
read-only check's (sections A2 and D of scripts/check_before_tenancy_keys.sql),
which counts what that migration will do. The clean-up and the check keep more
on purpose, as their comments say, but all three read the same kinds of use,
so a kind added to one fails here until the others read it too."""

import re

import pytest

from backend.data.account_erasure.shared_agents import (
    _LEAVING_MEMBER_GRAPHS_OTHERS_USE,
)
from backend.util.testing import MIGRATIONS

# The tables whose rows make a workflow used outside its organization: an
# entry, preset or run, a listing version, a grant, and a workflow that runs it
# as a sub-workflow (or that it runs, which follows a kept one).
USES = {
    "LibraryAgent",
    "AgentPreset",
    "AgentGraphExecution",
    "StoreListingVersion",
    "AgentGraphGrant",
    "AgentNode",
}
# What a copy reads besides: the workflows themselves, what narrows a listing,
# an expert's use or a grant to someone outside, and an owner's personal
# organization.
BESIDES = {
    "AgentGraph",
    "StoreListing",
    "ExpertWorkflow",
    "Expert",
    "OrgMember",
    "Team",
    "Organization",
}
_CHECK = MIGRATIONS.parent / "scripts" / "check_before_tenancy_keys.sql"
_CLEAN_UP = MIGRATIONS / "20261222120000_fill_rows_the_rollout_left" / "migration.sql"


def _between(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


def _copies() -> dict[str, tuple[str, set[str]]]:
    """Each copy's SQL, and the kinds of use it must read."""
    check = _CHECK.read_text(encoding="utf-8")
    clean_up = _CLEAN_UP.read_text(encoding="utf-8")
    return {
        "erasure": (_LEAVING_MEMBER_GRAPHS_OTHERS_USE, USES),
        "clean-up": (
            _between(
                clean_up,
                "INSERT INTO gone_workflow_in_use",
                "ANALYZE gone_workflow_in_use",
            ),
            USES,
        ),
        "check, section D": (
            _between(check, 'in_use ("id") AS (', "-- E. What the guards"),
            USES,
        ),
        # It counts the used workflows, not the sub-workflows they run: its
        # nodes are those of a workflow outside that runs one.
        "check, section A2": (
            _between(
                check,
                "UNION ALL SELECT 'AgentGraph ids there someone outside uses",
                "-- OAuth apps there:",
            ),
            USES,
        ),
    }


# A workflow outside that runs it: a node, in its parent workflow, whose
# sub-workflow is the workflow itself (g). The sub-workflows a kept workflow
# runs are read the other way round, so this tells the two apart.
_RUN_FROM_OUTSIDE = re.compile(
    r'JOIN\s+(?:\{schema_prefix\})?"AgentGraph"\s+parent\b.*?'
    r"n\.\"constantInput\"->>'graph_id'\s*=\s*g\.\"id\"",
    re.DOTALL,
)


@pytest.mark.parametrize("copy", list(_copies()))
def test_each_copy_of_the_outside_use_rule_reads_the_same_kinds_of_use(copy: str):
    sql, uses = _copies()[copy]
    tables = set(re.findall(r'(?:FROM|JOIN)\s+(?:\{schema_prefix\})?"(\w+)"', sql))

    assert tables - BESIDES == uses
    assert _RUN_FROM_OUTSIDE.search(sql)
