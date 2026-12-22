"""A memory graph reduced to the names of what is in it, for the reset
tests. Not collected by pytest."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock


class FakeGraph:
    """``erase_scope`` counts and deletes its nodes through ``driver`` (patch
    ``erase.open_driver`` with it); the ingestion worker adds an episode's
    name through ``add_episode`` (patch ``ingest._add_episode`` with it)."""

    def __init__(self, nodes: list[str] | None = None) -> None:
        self.nodes = list(nodes or [])

    def driver(self, _scope: Any) -> MagicMock:
        driver = MagicMock()
        driver.execute_query = AsyncMock(side_effect=self._query)
        driver.close = AsyncMock()
        return driver

    async def _query(self, query: str, **_kwargs: Any) -> tuple:
        if "DETACH DELETE" in query:
            self.nodes.clear()
            return ([], None, None)
        return ([{"c": len(self.nodes)}], None, None)

    async def add_episode(
        self, _client: Any, _group_id: str, payload: dict, _episode: Any = None
    ) -> SimpleNamespace:
        self.nodes.append(payload["name"])
        return SimpleNamespace(edges=[])
