"""Unit tests for the finding-fact label: the Cypher it sends, and that it
writes only with ``--apply`` and under the graph's write lock. What the label
does to recall on a real graph is in
``label_finding_facts_integration_test.py``.
"""

import argparse
from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.graphiti import scope_lock
from backend.copilot.graphiti.recall import live_fact_predicate
from backend.copilot.graphiti.recall_fake_redis import FakeRedis
from backend.copilot.graphiti.scope import write_lock_key

from . import label_finding_facts as label

_LOCK = write_lock_key("user_a")


def _driver(*pages: list[dict]) -> AsyncMock:
    driver = AsyncMock()
    driver.graph_name = "user_a"
    driver.execute_query.side_effect = [(rows, [], None) for rows in pages]
    return driver


class TestLabelGraph:
    @pytest.mark.asyncio
    async def test_a_dry_run_only_counts(self) -> None:
        driver = _driver([{"uuid": "f1"}, {"uuid": "f2"}])

        found = await label.label_graph(driver, apply=False)

        assert (found.facts, found.graphs) == (2, 1)
        [read] = driver.execute_query.await_args_list
        assert read.args[0] == label.FINDING_ONLY_FACTS_QUERY
        assert "SET" not in read.args[0]

    @pytest.mark.asyncio
    async def test_apply_labels_what_it_read_holding_the_lock(
        self, lock_redis: FakeRedis
    ) -> None:
        held: list[bool] = []
        answers = iter([[{"uuid": "f1"}, {"uuid": "f2"}], []])

        async def record(query: str, **params: object):
            held.append(_LOCK in lock_redis.values)
            return next(answers), [], None

        driver = _driver()
        driver.execute_query.side_effect = record
        found = await label.label_graph(driver, apply=True)

        assert found.facts == 2
        read, write = driver.execute_query.await_args_list
        assert read.args[0] == label.FINDING_ONLY_FACTS_QUERY
        assert write.args[0] == label.LABEL_FACTS_QUERY
        assert write.kwargs == {"rows": [{"uuid": "f1"}, {"uuid": "f2"}]}
        assert held == [True, True]
        assert _LOCK not in lock_redis.values, "the lock outlived the run"

    @pytest.mark.asyncio
    async def test_a_busy_graph_is_skipped_with_nothing_written(
        self, lock_redis: FakeRedis
    ) -> None:
        lock_redis.values[_LOCK] = "another writer"
        driver = _driver()

        with patch.object(label, "BACKFILL_LOCK_WAIT_SECONDS", 0):
            found = await label.label_graph(driver, apply=True)

        assert (found.busy, found.facts) == (1, 0)
        driver.execute_query.assert_not_awaited()


class TestQueries:
    def test_only_a_live_fact_whose_sources_are_all_findings_is_read(self) -> None:
        """A fact with any other source episode, or with one that no longer
        exists, is not; nor is a fact already labelled."""
        query = label.FINDING_ONLY_FACTS_QUERY
        assert live_fact_predicate("e") in query
        assert "ep.name STARTS WITH 'finding_'" in query
        assert "count(DISTINCT ep) AS findings" in query
        assert "WHERE findings = size(e.episodes)" in query
        assert "size(coalesce(e.episodes, [])) > 0" in query
        assert "NOT coalesce(e.derived_from = 'finding', false)" in query

    def test_the_label_is_what_recall_and_ratification_read(self) -> None:
        query = label.LABEL_FACTS_QUERY
        assert live_fact_predicate("e") in query, "a forget is overwritten"
        assert "e.status = 'tentative'" in query
        assert "e.source_kind = 'assistant_derived'" in query
        assert "e.derived_from = 'finding'" in query


@pytest.mark.asyncio
async def test_main_exits_1_when_a_graph_must_be_run_again() -> None:
    busy = label.FindingFacts(facts=3, graphs=1, busy=1)
    with patch.object(label, "label_all_graphs", AsyncMock(return_value=busy)):
        code = await label.main(argparse.Namespace(apply=True, graph=None))

    assert code == 1


def test_the_lock_is_the_ingestion_workers() -> None:
    assert label.graph_write_lock is scope_lock.graph_write_lock
