"""Tests for the admin memory inspector routes."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import (
    DreamPassPhase,
    DreamPassRoute,
    DreamPassStatus,
    DreamPassTrigger,
)
from redis.exceptions import ResponseError

from backend.api.features.experts.models import PROTECTED_SOUL_RULES, Expert
from backend.copilot.dream.cancel import DreamPassCancel
from backend.copilot.dream.schemas import DreamPassUsage, IngestionDrainStatus
from backend.copilot.graphiti.client import derive_memory_group_id
from backend.copilot.graphiti.recall import live_fact_predicate
from backend.data.dream_pass_models import (
    DreamPassApplied,
    DreamPassOperations,
    DreamPassRecord,
    DreamPhaseOutputs,
)

from .memory_admin_routes import ADMIN_CANCEL_REASON
from .memory_admin_routes import router as memory_admin_router

app = fastapi.FastAPI()
app.include_router(memory_admin_router)

client = fastapi.testclient.TestClient(app)

_MOCK_MODULE = "backend.api.features.admin.memory_admin_routes"


@pytest.fixture(autouse=True)
def setup_app_admin_auth(mock_jwt_admin):
    """Admin auth override for all tests in this module."""
    app.dependency_overrides[get_jwt_payload] = mock_jwt_admin["get_jwt_payload"]
    yield
    app.dependency_overrides.clear()


def _driver_returning(*query_results) -> AsyncMock:
    """Build a mocked AutoGPTFalkorDriver whose ``execute_query`` returns
    each value in turn (one per call)."""
    driver = AsyncMock()
    driver.execute_query.side_effect = [(r, None, None) for r in query_results]
    driver.close = AsyncMock()
    return driver


def _opened_group(open_driver: MagicMock) -> str:
    """Group of the one scope the route opened a driver on."""
    open_driver.assert_called_once()
    return open_driver.call_args.args[0].group_id


def _expert(
    expert_id: str,
) -> Expert:
    return Expert(
        id=expert_id,
        name="Memory Expert",
        avatar_url=None,
        role="Researcher",
        tagline=None,
        bio=None,
        skills=[],
        identity="Keep this expert's memory isolated.",
        voice_preferences="",
        boundaries="",
        protected_soul_rules=list(PROTECTED_SOUL_RULES),
        is_template=False,
        source_template_id=None,
        is_archived=False,
        workflows=[],
    )


class TestOverview:
    def test_returns_counts_for_all_node_types(self) -> None:
        # Returns one row per count query in order: entities, episodes,
        # relates_to, mentions, communities.
        driver = _driver_returning(
            [{"c": 107}],  # entities
            [{"c": 36}],  # episodes
            [{"c": 104}],  # relates_to
            [{"c": 153}],  # mentions
            [{"c": 30}],  # communities
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/admin/memory/abc/overview")
        assert resp.status_code == 200
        body = resp.json()
        assert body["user_id"] == "abc"
        assert body["group_id"] == "user_abc"
        assert body["entities"] == 107
        assert body["episodes"] == 36
        assert body["relates_to_edges"] == 104
        assert body["mentions_edges"] == 153
        assert body["communities"] == 30
        # Driver must be closed even on success
        driver.close.assert_awaited_once()

    def test_me_resolves_to_caller_id(self, mock_jwt_admin) -> None:
        driver = _driver_returning(
            [{"c": 0}], [{"c": 0}], [{"c": 0}], [{"c": 0}], [{"c": 0}]
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/admin/memory/me/overview")
        assert resp.status_code == 200
        body = resp.json()
        # 'me' resolved to the caller's admin_user_id from mock_jwt_admin
        assert body["user_id"] == mock_jwt_admin["user_id"]

    def test_invalid_user_id_returns_400(self) -> None:
        resp = client.get("/admin/memory/!!!invalid!!!/overview")
        assert resp.status_code == 400

    def test_missing_graph_returns_zeros(self) -> None:
        # Simulate the FalkorDB error for a database that doesn't exist yet.
        driver = AsyncMock()
        driver.execute_query.side_effect = ResponseError(
            "Invalid graph operation on empty key"
        )
        driver.close = AsyncMock()
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/admin/memory/abc/overview")
        assert resp.status_code == 200
        body = resp.json()
        assert body["entities"] == 0
        assert body["communities"] == 0

    def test_unexpected_cypher_error_propagates(self) -> None:
        """A Cypher typo / unrelated FalkorDB error must NOT be swallowed
        as a zero count — admins need to see the failure."""
        driver = AsyncMock()
        driver.execute_query.side_effect = ResponseError("syntax error near 'MATHC'")
        driver.close = AsyncMock()
        # Surface the underlying exception instead of letting the test
        # client convert it to a 500 — we want to assert the exact type
        # propagated past _count.
        bare_client = fastapi.testclient.TestClient(app, raise_server_exceptions=True)
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            with pytest.raises(ResponseError, match="MATHC"):
                bare_client.get("/admin/memory/abc/overview")
        # Driver must still be closed even when the query blows up.
        driver.close.assert_awaited_once()

    def test_non_response_error_propagates(self) -> None:
        """Non-FalkorDB exceptions (e.g. a programming TypeError) must not
        be silently zeroed."""
        driver = AsyncMock()
        driver.execute_query.side_effect = TypeError("bad query param")
        driver.close = AsyncMock()
        bare_client = fastapi.testclient.TestClient(app, raise_server_exceptions=True)
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            with pytest.raises(TypeError, match="bad query param"):
                bare_client.get("/admin/memory/abc/overview")
        driver.close.assert_awaited_once()


class TestExpertMemoryScope:
    def test_invalid_autopilot_scope_is_400_before_driver(self) -> None:
        with (
            patch(
                f"{_MOCK_MODULE}.MemoryScope.for_user",
                side_effect=ValueError("invalid memory owner"),
            ),
            patch(f"{_MOCK_MODULE}.open_driver") as open_driver,
        ):
            resp = client.get("/admin/memory/abc/overview")

        assert resp.status_code == 400
        assert resp.json() == {"detail": "invalid memory owner"}
        open_driver.assert_not_called()

    def test_invalid_expert_scope_is_400_before_driver(self) -> None:
        expert_id = "expert-owned"
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert(expert_id)),
            ),
            patch(
                f"{_MOCK_MODULE}.MemoryScope.for_expert",
                side_effect=ValueError("invalid expert memory scope"),
            ),
            patch(f"{_MOCK_MODULE}.open_driver") as open_driver,
        ):
            resp = client.get(f"/admin/memory/abc/experts/{expert_id}/graph")

        assert resp.status_code == 400
        assert resp.json() == {"detail": "invalid expert memory scope"}
        open_driver.assert_not_called()

    def test_owned_expert_opens_exact_server_derived_group(self) -> None:
        expert_id = "expert-owned"
        expected_group = derive_memory_group_id("abc", expert_id)
        driver = _driver_returning(
            [{"c": 1}], [{"c": 2}], [{"c": 3}], [{"c": 4}], [{"c": 5}]
        )
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert(expert_id)),
            ) as get_expert,
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver) as open_driver,
        ):
            resp = client.get(f"/admin/memory/abc/experts/{expert_id}/overview")

        assert resp.status_code == 200
        assert resp.json()["expert_id"] == expert_id
        assert resp.json()["group_id"] == expected_group
        get_expert.assert_awaited_once_with("abc", expert_id, include_workflows=False)
        assert _opened_group(open_driver) == expected_group

    def test_owned_expert_graph_uses_expert_group(self) -> None:
        expert_id = "expert-owned"
        expected_group = derive_memory_group_id("abc", expert_id)
        driver = _driver_returning([], [], [])
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert(expert_id)),
            ),
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver) as open_driver,
        ):
            resp = client.get(f"/admin/memory/abc/experts/{expert_id}/graph")

        assert resp.status_code == 200
        assert resp.json()["expert_id"] == expert_id
        assert resp.json()["group_id"] == expected_group
        assert _opened_group(open_driver) == expected_group

    @pytest.mark.parametrize(
        "endpoint", ["overview", "graph", "entities", "facts", "communities"]
    )
    def test_unowned_expert_is_404_before_driver(self, endpoint: str) -> None:
        expert_id = "expert-owned-by-another-user"
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=None),
            ) as get_expert,
            patch(f"{_MOCK_MODULE}.open_driver") as open_driver,
        ):
            resp = client.get(f"/admin/memory/abc/experts/{expert_id}/{endpoint}")

        assert resp.status_code == 404
        assert resp.json() == {"detail": "Expert not found"}
        get_expert.assert_awaited_once_with("abc", expert_id, include_workflows=False)
        open_driver.assert_not_called()

    @pytest.mark.parametrize("endpoint", ["entities", "facts", "communities"])
    def test_owned_expert_list_uses_server_derived_group(self, endpoint: str) -> None:
        expert_id = "expert-owned"
        expected_group = derive_memory_group_id("abc", expert_id)
        driver = _driver_returning([])
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert(expert_id)),
            ) as get_expert,
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver) as open_driver,
        ):
            resp = client.get(f"/admin/memory/abc/experts/{expert_id}/{endpoint}")

        assert resp.status_code == 200
        get_expert.assert_awaited_once_with("abc", expert_id, include_workflows=False)
        assert _opened_group(open_driver) == expected_group

    @pytest.mark.parametrize("endpoint", ["entities", "facts", "communities"])
    def test_list_without_expert_id_remains_autopilot(self, endpoint: str) -> None:
        driver = _driver_returning([])
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(),
            ) as get_expert,
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver) as open_driver,
        ):
            resp = client.get(f"/admin/memory/abc/{endpoint}")

        assert resp.status_code == 200
        get_expert.assert_not_awaited()
        assert _opened_group(open_driver) == "user_abc"

    @pytest.mark.parametrize(
        "endpoint", ["overview", "graph", "entities", "facts", "communities"]
    )
    def test_overlong_expert_id_is_422_before_lookup_or_driver(
        self, endpoint: str
    ) -> None:
        expert_id = "x" * 129
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(),
            ) as get_expert,
            patch(f"{_MOCK_MODULE}.open_driver") as open_driver,
        ):
            resp = client.get(f"/admin/memory/abc/experts/{expert_id}/{endpoint}")

        assert resp.status_code == 422
        get_expert.assert_not_awaited()
        open_driver.assert_not_called()

    @pytest.mark.parametrize("endpoint", ["overview", "graph"])
    def test_account_routes_ignore_expert_id_query_param(self, endpoint: str) -> None:
        """Scope is path-structural now — a stray ``?expert_id=`` on an
        account route is an unknown query param and must not switch the
        response to an expert graph."""
        driver = (
            _driver_returning(
                [{"c": 0}], [{"c": 0}], [{"c": 0}], [{"c": 0}], [{"c": 0}]
            )
            if endpoint == "overview"
            else _driver_returning([], [], [])
        )
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(),
            ) as get_expert,
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver) as open_driver,
        ):
            resp = client.get(
                f"/admin/memory/abc/{endpoint}", params={"expert_id": "expert-owned"}
            )

        assert resp.status_code == 200
        assert resp.json()["expert_id"] is None
        assert resp.json()["group_id"] == "user_abc"
        get_expert.assert_not_awaited()
        assert _opened_group(open_driver) == "user_abc"

    @pytest.mark.parametrize("endpoint", ["overview", "graph"])
    def test_raw_group_id_query_cannot_select_memory_scope(self, endpoint: str) -> None:
        driver = (
            _driver_returning(
                [{"c": 0}], [{"c": 0}], [{"c": 0}], [{"c": 0}], [{"c": 0}]
            )
            if endpoint == "overview"
            else _driver_returning([], [], [])
        )
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(),
            ) as get_expert,
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver) as open_driver,
        ):
            resp = client.get(
                f"/admin/memory/abc/{endpoint}",
                params={"group_id": "expert_attacker_controlled"},
            )

        assert resp.status_code == 200
        assert resp.json()["expert_id"] is None
        assert resp.json()["group_id"] == "user_abc"
        get_expert.assert_not_awaited()
        assert _opened_group(open_driver) == "user_abc"

    @pytest.mark.parametrize("endpoint", ["overview", "graph"])
    def test_max_length_expert_id_reaches_owned_scope_lookup(
        self, endpoint: str
    ) -> None:
        expert_id = "x" * 128
        driver = (
            _driver_returning(
                [{"c": 0}], [{"c": 0}], [{"c": 0}], [{"c": 0}], [{"c": 0}]
            )
            if endpoint == "overview"
            else _driver_returning([], [], [])
        )
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert(expert_id)),
            ) as get_expert,
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver),
        ):
            resp = client.get(f"/admin/memory/abc/experts/{expert_id}/{endpoint}")

        assert resp.status_code == 200
        get_expert.assert_awaited_once_with("abc", expert_id, include_workflows=False)

    @pytest.mark.parametrize("endpoint", ["overview", "graph"])
    def test_failed_cross_user_expert_scope_is_audited(
        self, mock_jwt_admin, endpoint: str
    ) -> None:
        expert_id = "missing-expert"
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=None),
            ),
            patch(f"{_MOCK_MODULE}.open_driver") as open_driver,
            patch(f"{_MOCK_MODULE}.logger.info") as audit_log,
        ):
            resp = client.get(f"/admin/memory/abc/experts/{expert_id}/{endpoint}")

        assert resp.status_code == 404
        open_driver.assert_not_called()
        audit_log.assert_called_once()
        message = audit_log.call_args.args[0]
        assert mock_jwt_admin["user_id"] in message
        assert f"scope expert {expert_id!r}" in message
        assert "group None" not in message

    def test_failed_expert_scope_escapes_control_chars_in_audit(
        self, mock_jwt_admin
    ) -> None:
        expert_id = "missing\nforged-record"
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=None),
            ),
            patch(f"{_MOCK_MODULE}.open_driver") as open_driver,
            patch(f"{_MOCK_MODULE}.logger.info") as audit_log,
        ):
            resp = client.get(
                f"/admin/memory/abc/experts/{quote(expert_id, safe='')}/overview"
            )

        assert resp.status_code == 404
        open_driver.assert_not_called()
        message = audit_log.call_args.args[0]
        assert "missing\\nforged-record" in message
        assert "\n" not in message

    def test_failed_cross_user_autopilot_scope_is_audited(self, mock_jwt_admin) -> None:
        with (
            patch(
                f"{_MOCK_MODULE}.MemoryScope.for_user",
                side_effect=ValueError("invalid memory owner"),
            ),
            patch(f"{_MOCK_MODULE}.open_driver") as open_driver,
            patch(f"{_MOCK_MODULE}.logger.info") as audit_log,
        ):
            resp = client.get("/admin/memory/abc/overview")

        assert resp.status_code == 400
        open_driver.assert_not_called()
        audit_log.assert_called_once()
        message = audit_log.call_args.args[0]
        assert mock_jwt_admin["user_id"] in message
        assert "scope Otto" in message
        assert "group None" not in message

    @pytest.mark.parametrize(
        "endpoint", ["overview", "graph", "entities", "facts", "communities"]
    )
    def test_non_admin_expert_request_never_reaches_lookup_or_driver(
        self, mock_jwt_user, endpoint: str
    ) -> None:
        app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(),
            ) as get_expert,
            patch(f"{_MOCK_MODULE}.open_driver") as open_driver,
        ):
            resp = client.get(f"/admin/memory/abc/experts/expert-owned/{endpoint}")

        assert resp.status_code == 403
        get_expert.assert_not_awaited()
        open_driver.assert_not_called()

    def test_cross_user_expert_audit_records_resolved_scope(
        self, mock_jwt_admin
    ) -> None:
        expert_id = "expert-owned"
        expected_group = derive_memory_group_id("abc", expert_id)
        driver = _driver_returning([], [], [])
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert(expert_id)),
            ),
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver),
            patch(f"{_MOCK_MODULE}.logger.info") as audit_log,
        ):
            resp = client.get(f"/admin/memory/abc/experts/{expert_id}/graph")

        assert resp.status_code == 200
        audit_log.assert_called_once()
        message = audit_log.call_args.args[0]
        assert mock_jwt_admin["user_id"] in message
        assert expert_id in message
        assert expected_group in message

    def test_cross_user_autopilot_audit_records_resolved_scope(
        self, mock_jwt_admin
    ) -> None:
        driver = _driver_returning(
            [{"c": 0}], [{"c": 0}], [{"c": 0}], [{"c": 0}], [{"c": 0}]
        )
        with (
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver),
            patch(f"{_MOCK_MODULE}.logger.info") as audit_log,
        ):
            resp = client.get("/admin/memory/abc/overview")

        assert resp.status_code == 200
        audit_log.assert_called_once()
        message = audit_log.call_args.args[0]
        assert mock_jwt_admin["user_id"] in message
        assert "Otto (group user_abc)" in message


class TestListEntities:
    def test_returns_entity_summaries(self) -> None:
        driver = _driver_returning(
            [
                {"uuid": "e1", "name": "Alice", "summary": "engineer"},
                {"uuid": "e2", "name": "Atlas", "summary": None},
            ]
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/admin/memory/abc/entities?limit=10")
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 2
        assert items[0]["name"] == "Alice"
        assert items[1]["summary"] is None

    def test_cross_user_audit_includes_autopilot_group(self, mock_jwt_admin) -> None:
        driver = _driver_returning([])
        with (
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver),
            patch(f"{_MOCK_MODULE}.logger.info") as audit_log,
        ):
            resp = client.get("/admin/memory/abc/entities")

        assert resp.status_code == 200
        audit_log.assert_called_once()
        message = audit_log.call_args.args[0]
        assert mock_jwt_admin["user_id"] in message
        assert "Otto (group user_abc)" in message
        assert "group None" not in message

    def test_limit_above_cap_rejected_with_422(self) -> None:
        """The entities route caps ``limit`` at 10000 via FastAPI Query
        validation. Anything beyond gets a 422 — not a 500 from a runaway
        Cypher LIMIT clause."""
        resp = client.get("/admin/memory/abc/entities?limit=10001")
        assert resp.status_code == 422


class TestListFacts:
    def test_default_returns_any_status(self) -> None:
        driver = _driver_returning(
            [
                {
                    "uuid": "e1",
                    "source": "Alice",
                    "target": "Atlas",
                    "name": "works_on",
                    "fact": "Alice works on Atlas",
                    "status": "active",
                    "scope": "real:global",
                    "confidence": 0.9,
                    "created_at": "2026-05-19T10:00:00Z",
                    "expired_at": None,
                }
            ]
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/admin/memory/abc/facts")
        assert resp.status_code == 200
        # No status filter applied → query shouldn't include WHERE on status
        call_query = driver.execute_query.call_args.args[0]
        assert "e.status = $status" not in call_query
        assert resp.json()["items"][0]["source"] == "Alice"

    def test_status_filter_passed_to_cypher(self) -> None:
        driver = _driver_returning([])
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get(
                "/admin/memory/abc/facts?status=superseded&scope=project:atlas"
            )
        assert resp.status_code == 200
        kwargs = driver.execute_query.call_args.kwargs
        assert kwargs["status"] == "superseded"
        assert kwargs["scope"] == "project:atlas"

    def test_status_must_be_valid_enum(self) -> None:
        resp = client.get("/admin/memory/abc/facts?status=garbage")
        assert resp.status_code == 422

    def test_active_filter_uses_the_recall_live_test(self) -> None:
        """The "active" filter lists what recall would return, tentatives
        aside: an expired edge still stamped active, or a legacy edge with no
        status, is judged the way recall judges it."""
        driver = _driver_returning([])
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/admin/memory/abc/facts?status=active")
        assert resp.status_code == 200
        query = driver.execute_query.call_args.args[0]
        assert live_fact_predicate("e", include_tentative=False) in query
        assert "status" not in driver.execute_query.call_args.kwargs

    def test_a_forgotten_fact_lists_the_text_its_forget_kept(self) -> None:
        """A forget leaves a placeholder where graphiti reads the sentence
        and keeps the text in ``fact_redacted`` / ``name_redacted`` for this
        audit list."""
        driver = _driver_returning([])
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/admin/memory/abc/facts")
        assert resp.status_code == 200
        query = driver.execute_query.call_args.args[0]
        assert "coalesce(e.name_redacted, e.name) AS name" in query
        assert "coalesce(e.fact_redacted, e.fact) AS fact" in query


class TestListCommunities:
    def test_returns_community_summaries(self) -> None:
        driver = _driver_returning(
            [
                {
                    "uuid": "c1",
                    "name": "Card art",
                    "summary": "MTG card illustrations",
                    "member_count": 7,
                },
                {
                    "uuid": "c2",
                    "name": "Engineering",
                    "summary": "Software work",
                    "member_count": 4,
                },
            ]
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/admin/memory/abc/communities?limit=10")
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 2
        # Member counts come through correctly
        assert items[0]["member_count"] == 7


class TestGraph:
    def test_missing_graph_returns_empty(self) -> None:
        driver = AsyncMock()
        driver.execute_query.side_effect = ResponseError("no such graph")
        driver.close = AsyncMock()
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/admin/memory/abc/graph")
        assert resp.status_code == 200
        body = resp.json()
        assert body["nodes"] == []
        assert body["edges"] == []

    def test_unexpected_error_propagates(self) -> None:
        """A non-graph-not-found FalkorDB error must surface, not be
        hidden behind an empty graph payload."""
        driver = AsyncMock()
        driver.execute_query.side_effect = ResponseError("syntax error near 'MATHC'")
        driver.close = AsyncMock()
        bare_client = fastapi.testclient.TestClient(app, raise_server_exceptions=True)
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            with pytest.raises(ResponseError, match="MATHC"):
                bare_client.get("/admin/memory/abc/graph")
        driver.close.assert_awaited_once()

    def test_shows_audit_text_and_a_tombstones_stamp(self) -> None:
        """A forgotten edge shows the text its forget kept; an episode a hard
        forget emptied shows only when it was emptied."""
        stamp = "2026-09-26T12:00:00+00:00"
        driver = _driver_returning(
            [
                {
                    "uuid": "alice",
                    "node_id": 0,
                    "name": "Alice",
                    "summary": "",
                    "all_labels": [],
                }
            ],
            [
                {
                    "uuid": "ep1",
                    "node_id": 1,
                    "name": "conversation_s1",
                    "summary": None,
                    "hard_deleted_at": stamp,
                    "all_labels": ["Episodic"],
                }
            ],
            [],
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get(
                "/admin/memory/abc/graph?include_episodes=true"
                "&include_communities=false"
            )
        assert resp.status_code == 200
        nodes = {node["uuid"]: node for node in resp.json()["nodes"]}
        assert nodes["ep1"]["hard_deleted_at"] == stamp
        assert nodes["alice"]["hard_deleted_at"] is None
        node_query = driver.execute_query.await_args_list[1].args[0]
        assert "toString(n.hard_deleted_at) AS hard_deleted_at" in node_query
        assert "content" not in node_query, "no episode text in the graph view"
        edge_query = driver.execute_query.await_args_list[2].args[0]
        assert "coalesce(e.name_redacted, e.name) AS name" in edge_query
        assert "coalesce(e.fact_redacted, e.fact) AS fact" in edge_query

    @staticmethod
    def _node(uuid: str, node_id: int = 0) -> dict:
        return {
            "uuid": uuid,
            "node_id": node_id,
            "name": uuid,
            "summary": "",
            "all_labels": ["Entity"],
        }

    @staticmethod
    def _edge(uuid: str, source: str, target: str) -> dict:
        return {"uuid": uuid, "label": "RELATES_TO", "source": source, "target": target}

    def test_graph_exactly_at_limits_is_not_truncated(self) -> None:
        """A graph with exactly node_limit nodes and edge_limit edges is
        returned whole, so nothing was cut (#16733)."""
        driver = _driver_returning(
            [self._node("a"), self._node("b")],
            [self._edge("e1", "a", "b")],
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get(
                "/admin/memory/abc/graph?node_limit=2&edge_limit=1"
                "&include_communities=false"
            )
        assert resp.status_code == 200
        body = resp.json()
        assert [n["uuid"] for n in body["nodes"]] == ["a", "b"]
        assert [e["uuid"] for e in body["edges"]] == ["e1"]
        assert body["truncated"] is False
        # One row past each limit is fetched to tell "exactly N" from "more".
        node_call, edge_call = driver.execute_query.await_args_list
        assert node_call.kwargs["limit"] == 3
        assert edge_call.kwargs["limit"] == 2

    def test_node_beyond_limit_truncates(self) -> None:
        driver = _driver_returning(
            [self._node("a"), self._node("b"), self._node("c")],
            [],
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get(
                "/admin/memory/abc/graph?node_limit=2&include_communities=false"
            )
        body = resp.json()
        assert [n["uuid"] for n in body["nodes"]] == ["a", "b"]
        assert body["truncated"] is True

    def test_node_beyond_limit_in_a_later_label_truncates(self) -> None:
        """Entities fill node_limit exactly; a community row is the one cut."""
        driver = _driver_returning(
            [self._node("a"), self._node("b")],
            [self._node("c1")],
            [],
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/admin/memory/abc/graph?node_limit=2")
        body = resp.json()
        assert [n["uuid"] for n in body["nodes"]] == ["a", "b"]
        assert body["truncated"] is True

    def test_edge_limit_counts_only_connections_between_visible_nodes(self) -> None:
        nodes = [self._node("a", 5), self._node("b", 6), self._node("c", 261)]
        node_ids = {node["uuid"]: node["node_id"] for node in nodes}
        edges = [
            self._edge("hidden-target-1", "a", "c"),
            self._edge("hidden-source-1", "c", "a"),
            self._edge("hidden-target-2", "a", "c"),
            self._edge("hidden-source-2", "c", "a"),
            self._edge("visible", "b", "a"),
        ]

        async def query(cypher: str, *, limit: int, **params):
            if "MATCH (n:Entity" in cypher:
                return nodes[:limit], [], None

            visible_edges = edges
            if "node_uuid_buckets" in params:
                buckets = params["node_uuid_buckets"]
                for endpoint, key in [("src", "source"), ("tgt", "target")]:
                    predicate = (
                        f"{endpoint}.uuid IN "
                        f"$node_uuid_buckets[id({endpoint}) % size($node_uuid_buckets)]"
                    )
                    if predicate in cypher:
                        assert cypher.index(predicate) < cypher.index("LIMIT")
                        visible_edges = [
                            edge
                            for edge in visible_edges
                            if edge[key] in buckets[node_ids[edge[key]] % len(buckets)]
                        ]

            return visible_edges[:limit], [], None

        driver = AsyncMock()
        driver.execute_query.side_effect = query
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get(
                "/admin/memory/abc/graph?node_limit=2&edge_limit=1"
                "&include_communities=false"
            )

        assert resp.status_code == 200
        body = resp.json()
        assert [n["uuid"] for n in body["nodes"]] == ["a", "b"]
        assert [e["uuid"] for e in body["edges"]] == ["visible"]
        assert body["truncated"] is True
        assert all("node_id" not in node for node in body["nodes"])

    def test_edge_beyond_limit_truncates(self) -> None:
        driver = _driver_returning(
            [self._node("a"), self._node("b")],
            [self._edge("e1", "a", "b"), self._edge("e2", "b", "a")],
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get(
                "/admin/memory/abc/graph?edge_limit=1&include_communities=false"
            )
        body = resp.json()
        assert [e["uuid"] for e in body["edges"]] == ["e1"]
        assert body["truncated"] is True


class TestRebuildCommunitiesPolling:
    """POST /communities/rebuild is now fire-and-forget.

    It writes a JobStatus row, kicks off the scheduler via
    ``schedule_immediate_community_rebuild``, and returns 202 +
    job_id immediately. Frontend polls the GET endpoint to read
    progress; the work body fires asynchronously on the scheduler
    thread pool.
    """

    def test_returns_202_with_job_id(self) -> None:
        scheduler = MagicMock()
        scheduler.schedule_immediate_community_rebuild = AsyncMock(
            return_value={"scheduled": True, "job_id": "x", "kind": "rebuild"}
        )
        with (
            patch(f"{_MOCK_MODULE}.get_scheduler_client", return_value=scheduler),
            patch(
                f"{_MOCK_MODULE}.write_initial_status",
                new=_make_fake_initial_status("rebuild"),
            ),
        ):
            resp = client.post("/admin/memory/abc/communities/rebuild")
        assert resp.status_code == 202
        body = resp.json()
        assert body["kind"] == "rebuild"
        assert body["state"] == "queued"
        assert body["user_id"] == "abc"
        assert isinstance(body["job_id"], str)
        scheduler.schedule_immediate_community_rebuild.assert_awaited_once()
        # The job_id passed to the scheduler must match the one returned.
        call_kwargs = scheduler.schedule_immediate_community_rebuild.call_args.kwargs
        assert call_kwargs["job_id"] == body["job_id"]
        assert call_kwargs["user_id"] == "abc"

    def test_scheduler_failure_marks_errored_and_returns_500(self) -> None:
        scheduler = MagicMock()
        scheduler.schedule_immediate_community_rebuild = AsyncMock(
            side_effect=RuntimeError("scheduler unreachable")
        )
        mark_errored = AsyncMock()
        with (
            patch(f"{_MOCK_MODULE}.get_scheduler_client", return_value=scheduler),
            patch(
                f"{_MOCK_MODULE}.write_initial_status",
                new=_make_fake_initial_status("rebuild"),
            ),
            patch(f"{_MOCK_MODULE}.mark_errored", mark_errored),
        ):
            resp = client.post("/admin/memory/abc/communities/rebuild")
        assert resp.status_code == 500
        assert "scheduler unreachable" in resp.json()["detail"]
        # The just-queued JobStatus must be flipped to errored, not left
        # stuck on 'queued' for a job the scheduler never picked up.
        mark_errored.assert_awaited_once()
        assert mark_errored.call_args.kwargs["kind"] == "rebuild"


class TestNoExpertScopedMaintenance:
    """Maintenance is account-only by construction.

    The expert scope is structural (``/experts/{expert_id}/...``) and
    only the five read endpoints exist under it — there is no path at
    which a maintenance job could be aimed at an expert graph.
    """

    @pytest.mark.parametrize(
        "suffix",
        ["dream", "ratification", "nightly", "communities/rebuild"],
    )
    def test_maintenance_posts_do_not_exist_under_expert_scope(
        self, suffix: str
    ) -> None:
        with (
            patch(f"{_MOCK_MODULE}.get_scheduler_client") as get_scheduler,
            patch(
                f"{_MOCK_MODULE}.write_initial_status", new=AsyncMock()
            ) as write_status,
        ):
            resp = client.post(f"/admin/memory/abc/experts/expert-owned/{suffix}")

        assert resp.status_code == 404
        get_scheduler.assert_not_called()
        write_status.assert_not_awaited()

    @pytest.mark.parametrize(
        "endpoint", ["overview", "graph", "entities", "facts", "communities"]
    )
    def test_expert_read_paths_reject_post(self, endpoint: str) -> None:
        with patch(f"{_MOCK_MODULE}.get_scheduler_client") as get_scheduler:
            resp = client.post(f"/admin/memory/abc/experts/expert-owned/{endpoint}")

        assert resp.status_code == 405
        get_scheduler.assert_not_called()


class TestTriggerStatusGetEndpoints:
    """Each trigger has a paired GET that reads the JobStatus row."""

    def test_status_returns_404_for_unknown_job(self) -> None:
        with patch(f"{_MOCK_MODULE}.read_status", new=AsyncMock(return_value=None)):
            resp = client.get("/admin/memory/abc/nightly/missing-job-id")
        assert resp.status_code == 404

    def test_status_returns_403_when_user_mismatches(self) -> None:
        # A job owned by a different user must not be visible.
        status = _fake_status_row("nightly", "owned-by-someone-else")
        with patch(f"{_MOCK_MODULE}.read_status", new=AsyncMock(return_value=status)):
            resp = client.get("/admin/memory/abc/nightly/job-1")
        assert resp.status_code == 403

    def test_status_returns_job_row_for_owner(self) -> None:
        status = _fake_status_row("nightly", "abc")
        with patch(f"{_MOCK_MODULE}.read_status", new=AsyncMock(return_value=status)):
            resp = client.get("/admin/memory/abc/nightly/job-1")
        assert resp.status_code == 200
        body = resp.json()
        assert body["user_id"] == "abc"
        assert body["kind"] == "nightly"
        assert body["state"] == "queued"

    def test_each_kind_has_its_own_status_endpoint(self) -> None:
        """Pin the URL structure: nightly, dream, communities/rebuild
        each have a GET .../{job_id} sibling to their POST."""
        for kind, url in [
            ("nightly", "/admin/memory/abc/nightly/job-1"),
            ("dream_pass", "/admin/memory/abc/dream/job-1"),
            ("rebuild", "/admin/memory/abc/communities/rebuild/job-1"),
        ]:
            status = _fake_status_row(kind, "abc")
            with patch(
                f"{_MOCK_MODULE}.read_status",
                new=AsyncMock(return_value=status),
            ):
                resp = client.get(url)
            assert resp.status_code == 200, url
            assert resp.json()["kind"] == kind


def _make_fake_initial_status(kind: str):
    """A ``write_initial_status`` replacement that returns a fake
    ``JobStatus`` matching the requested kind + caller's user_id."""

    async def fake(*, kind: str, job_id: str, user_id: str):
        return _fake_status_row(kind, user_id, job_id=job_id)

    return fake


def _fake_status_row(kind: str, user_id: str, job_id: str = "job-1"):
    from datetime import datetime, timezone

    from backend.copilot.dream.job_status import JobStatus

    now = datetime.now(timezone.utc)
    return JobStatus(
        job_id=job_id,
        user_id=user_id,
        kind=kind,
        state="queued",
        started_at=now,
        updated_at=now,
    )


def _dream_pass_row(user_id: str) -> DreamPassRecord:
    started = datetime(2026, 9, 26, 3, 0, tzinfo=timezone.utc)
    return DreamPassRecord(
        id="p1",
        user_id=user_id,
        expert_id=None,
        scope_key=user_id,
        route=DreamPassRoute.ANTHROPIC_BATCH,
        trigger=DreamPassTrigger.EVAL,
        phase=DreamPassPhase.DONE,
        status=DreamPassStatus.COMPLETE,
        skip_reason=None,
        cancel_generation=0,
        provider_batch_id="msgbatch_sanitize",
        lease_token="tok",
        lease_expires_at=started + timedelta(hours=24),
        input_bundle=None,
        phase_outputs=DreamPhaseOutputs(),
        operations=DreamPassOperations(
            applied=DreamPassApplied(
                consolidated_count=2,
                dream_session_id="s1",
                ingestion_drain_status=IngestionDrainStatus.skipped,
            )
        ),
        usage=DreamPassUsage(total_cost_usd=0.011, discount_applied=0.5),
        window_start=None,
        window_end=None,
        error=None,
        created_at=started,
        started_at=started,
        submitted_at=started,
        applied_at=started + timedelta(minutes=7),
        completed_at=started + timedelta(minutes=7),
        updated_at=started + timedelta(minutes=7),
    )


class TestDreamPassRecord:
    """``GET /{user_id}/dream/{pass_id}/record`` reads the pass's durable row,
    and the ``DreamPassResult`` the eval driver scores, usage included."""

    def test_returns_the_row_and_the_result_read_off_it(self) -> None:
        read = AsyncMock(return_value=_dream_pass_row("abc"))
        with patch(f"{_MOCK_MODULE}.read_dream_pass", new=read):
            resp = client.get("/admin/memory/abc/dream/p1/record")

        assert resp.status_code == 200
        read.assert_awaited_once_with("p1", user_id="abc")
        body = resp.json()
        assert body["record"]["id"] == "p1"
        assert "lease_token" not in body["record"]
        assert body["record"]["status"] == "COMPLETE"
        assert body["record"]["trigger"] == "EVAL"
        result = body["result"]
        assert result["execution_path"] == "anthropic_batch"
        assert result["usage"]["total_cost_usd"] == 0.011
        assert result["consolidated_count"] == 2
        assert result["elapsed_seconds"] == 420.0
        assert result["skipped"] is False

    def test_me_reads_the_callers_own_pass(self, mock_jwt_admin) -> None:
        read = AsyncMock(return_value=_dream_pass_row(mock_jwt_admin["user_id"]))
        with patch(f"{_MOCK_MODULE}.read_dream_pass", new=read):
            resp = client.get("/admin/memory/me/dream/p1/record")

        assert resp.status_code == 200
        read.assert_awaited_once_with("p1", user_id=mock_jwt_admin["user_id"])

    def test_a_missing_or_another_users_pass_is_404(self) -> None:
        # The read is owner-scoped: another user's pass comes back as None,
        # exactly like a pass that does not exist.
        with patch(f"{_MOCK_MODULE}.read_dream_pass", new=AsyncMock(return_value=None)):
            resp = client.get("/admin/memory/abc/dream/p1/record")

        assert resp.status_code == 404

    def test_non_admin_gets_403_before_the_read(self, mock_jwt_user) -> None:
        app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
        read = AsyncMock()
        with patch(f"{_MOCK_MODULE}.read_dream_pass", new=read):
            resp = client.get("/admin/memory/abc/dream/p1/record")

        assert resp.status_code == 403
        read.assert_not_awaited()


class TestTriggerDreamPass:
    """``POST /{user_id}/dream`` hands ``force`` to the scheduler, for the
    pass's guard to expire a fresh open pass instead of skipping behind it."""

    def _post(self, url: str):
        scheduler = MagicMock()
        scheduler.schedule_immediate_dream_pass = AsyncMock(
            return_value={"scheduled": True, "job_id": "x", "kind": "dream_pass"}
        )
        with (
            patch(f"{_MOCK_MODULE}.get_scheduler_client", return_value=scheduler),
            patch(
                f"{_MOCK_MODULE}.write_initial_status",
                new=_make_fake_initial_status("dream_pass"),
            ),
        ):
            resp = client.post(url)
        return resp, scheduler.schedule_immediate_dream_pass

    def test_force_reaches_the_scheduler(self) -> None:
        resp, schedule = self._post("/admin/memory/abc/dream?force=true")

        assert resp.status_code == 202
        schedule.assert_awaited_once_with(
            user_id="abc", job_id=resp.json()["job_id"], force=True
        )

    def test_force_is_off_unless_asked_for(self) -> None:
        resp, schedule = self._post("/admin/memory/abc/dream")

        assert resp.status_code == 202
        assert schedule.call_args.kwargs["force"] is False

    def test_a_force_that_is_not_a_boolean_is_422(self) -> None:
        resp, schedule = self._post("/admin/memory/abc/dream?force=maybe")

        assert resp.status_code == 422
        schedule.assert_not_awaited()


def _cancelled_row(user_id: str) -> DreamPassRecord:
    return _dream_pass_row(user_id).model_copy(
        update={
            "status": DreamPassStatus.CANCELLED,
            "phase": DreamPassPhase.RECOMBINE,
            "cancel_generation": 1,
            "error": "testing",
            "operations": DreamPassOperations(),
            "usage": None,
        }
    )


class TestCancelDreamPass:
    """``POST /{user_id}/dream/{pass_id}/cancel`` closes an open pass's record
    CANCELLED and returns it; the pass stops at its next check."""

    def test_cancels_an_open_pass_and_returns_its_record(self) -> None:
        cancel = AsyncMock(
            return_value=DreamPassCancel(cancelled=True, record=_cancelled_row("abc"))
        )
        with patch(f"{_MOCK_MODULE}.cancel_dream_pass", new=cancel):
            resp = client.post(
                "/admin/memory/abc/dream/p1/cancel", json={"reason": "testing"}
            )

        assert resp.status_code == 200
        cancel.assert_awaited_once_with("p1", user_id="abc", reason="testing")
        body = resp.json()
        assert (body["record"]["status"], body["record"]["cancel_generation"]) == (
            "CANCELLED",
            1,
        )
        assert "lease_token" not in body["record"]
        assert body["result"]["error"] == "testing"
        assert body["result"]["skipped"] is False

    def test_without_a_reason_the_admin_default_is_recorded(self) -> None:
        cancel = AsyncMock(
            return_value=DreamPassCancel(cancelled=True, record=_cancelled_row("abc"))
        )
        with patch(f"{_MOCK_MODULE}.cancel_dream_pass", new=cancel):
            resp = client.post("/admin/memory/abc/dream/p1/cancel")

        assert resp.status_code == 200
        cancel.assert_awaited_once_with("p1", user_id="abc", reason=ADMIN_CANCEL_REASON)

    def test_a_reason_is_kept_without_its_surrounding_whitespace(self) -> None:
        cancel = AsyncMock(
            return_value=DreamPassCancel(cancelled=True, record=_cancelled_row("abc"))
        )
        with patch(f"{_MOCK_MODULE}.cancel_dream_pass", new=cancel):
            resp = client.post(
                "/admin/memory/abc/dream/p1/cancel", json={"reason": "  testing\n"}
            )

        assert resp.status_code == 200
        cancel.assert_awaited_once_with("p1", user_id="abc", reason="testing")

    def test_me_cancels_the_callers_own_pass(self, mock_jwt_admin) -> None:
        caller = mock_jwt_admin["user_id"]
        cancel = AsyncMock(
            return_value=DreamPassCancel(cancelled=True, record=_cancelled_row(caller))
        )
        with patch(f"{_MOCK_MODULE}.cancel_dream_pass", new=cancel):
            resp = client.post("/admin/memory/me/dream/p1/cancel")

        assert resp.status_code == 200
        assert cancel.call_args.kwargs["user_id"] == caller

    def test_a_missing_or_another_users_pass_is_404(self) -> None:
        # The cancel is owner-scoped: another user's pass reads back as None,
        # exactly like a pass that does not exist.
        cancel = AsyncMock(return_value=DreamPassCancel(cancelled=False, record=None))
        with patch(f"{_MOCK_MODULE}.cancel_dream_pass", new=cancel):
            resp = client.post("/admin/memory/abc/dream/p1/cancel")

        assert resp.status_code == 404

    def test_a_pass_that_already_ended_is_409(self) -> None:
        cancel = AsyncMock(
            return_value=DreamPassCancel(cancelled=False, record=_dream_pass_row("abc"))
        )
        with patch(f"{_MOCK_MODULE}.cancel_dream_pass", new=cancel):
            resp = client.post("/admin/memory/abc/dream/p1/cancel")

        assert resp.status_code == 409
        assert resp.json()["detail"] == "dream pass already complete"

    @pytest.mark.parametrize(
        "reason",
        ["", " ", "\t\n", "x" * 501],
        ids=["empty", "space", "whitespace", "overlong"],
    )
    def test_a_blank_or_overlong_reason_is_422_before_the_cancel(
        self, reason: str
    ) -> None:
        cancel = AsyncMock()
        with patch(f"{_MOCK_MODULE}.cancel_dream_pass", new=cancel):
            resp = client.post(
                "/admin/memory/abc/dream/p1/cancel", json={"reason": reason}
            )

        assert resp.status_code == 422
        cancel.assert_not_awaited()

    def test_non_admin_gets_403_before_the_cancel(self, mock_jwt_user) -> None:
        app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
        cancel = AsyncMock()
        with patch(f"{_MOCK_MODULE}.cancel_dream_pass", new=cancel):
            resp = client.post("/admin/memory/abc/dream/p1/cancel")

        assert resp.status_code == 403
        cancel.assert_not_awaited()

    def test_a_store_that_does_not_answer_is_500(self) -> None:
        cancel = AsyncMock(side_effect=TimeoutError())
        quiet_client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)
        with patch(f"{_MOCK_MODULE}.cancel_dream_pass", new=cancel):
            resp = quiet_client.post("/admin/memory/abc/dream/p1/cancel")

        assert resp.status_code == 500


class TestDreamPassList:
    """``GET /{user_id}/dream/passes`` lists a user's durable pass records,
    every scope, newest first, the open ones only when asked."""

    def test_lists_the_users_passes_newest_first(self) -> None:
        newer = _dream_pass_row("abc").model_copy(update={"id": "p2"})
        read = AsyncMock(return_value=[newer, _dream_pass_row("abc")])
        with patch(f"{_MOCK_MODULE}.read_user_passes", new=read):
            resp = client.get("/admin/memory/abc/dream/passes")

        assert resp.status_code == 200
        read.assert_awaited_once_with("abc", open_only=False, limit=20)
        passes = resp.json()["passes"]
        assert [p["id"] for p in passes] == ["p2", "p1"]
        assert passes[0]["status"] == "COMPLETE"

    def test_list_omits_live_lease_tokens(self) -> None:
        row = _dream_pass_row("abc")
        with patch(
            f"{_MOCK_MODULE}.read_user_passes", new=AsyncMock(return_value=[row])
        ):
            resp = client.get("/admin/memory/abc/dream/passes")
        assert resp.status_code == 200
        assert "lease_token" not in resp.json()["passes"][0]

    def test_the_open_ones_only_and_a_limit_reach_the_read(self) -> None:
        read = AsyncMock(return_value=[])
        with patch(f"{_MOCK_MODULE}.read_user_passes", new=read):
            resp = client.get("/admin/memory/abc/dream/passes?status=open&limit=5")

        assert resp.status_code == 200
        assert resp.json() == {"passes": []}
        read.assert_awaited_once_with("abc", open_only=True, limit=5)

    def test_me_lists_the_callers_own_passes(self, mock_jwt_admin) -> None:
        read = AsyncMock(return_value=[])
        with patch(f"{_MOCK_MODULE}.read_user_passes", new=read):
            resp = client.get("/admin/memory/me/dream/passes")

        assert resp.status_code == 200
        assert read.call_args.args == (mock_jwt_admin["user_id"],)

    def test_passes_is_never_read_as_a_job_id(self) -> None:
        job_status = AsyncMock()
        with (
            patch(f"{_MOCK_MODULE}.read_user_passes", new=AsyncMock(return_value=[])),
            patch(f"{_MOCK_MODULE}.read_status", new=job_status),
        ):
            resp = client.get("/admin/memory/abc/dream/passes")

        assert resp.status_code == 200
        job_status.assert_not_awaited()

    @pytest.mark.parametrize(
        "query", ["status=done", "limit=0", "limit=101", "limit=many"]
    )
    def test_a_bad_status_or_limit_is_422_before_the_read(self, query) -> None:
        read = AsyncMock()
        with patch(f"{_MOCK_MODULE}.read_user_passes", new=read):
            resp = client.get(f"/admin/memory/abc/dream/passes?{query}")

        assert resp.status_code == 422
        read.assert_not_awaited()

    def test_non_admin_gets_403_before_the_read(self, mock_jwt_user) -> None:
        app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
        read = AsyncMock()
        with patch(f"{_MOCK_MODULE}.read_user_passes", new=read):
            resp = client.get("/admin/memory/abc/dream/passes")

        assert resp.status_code == 403
        read.assert_not_awaited()


class TestAdminGating:
    """Non-admin callers must get 403 on every route."""

    def test_non_admin_gets_403(self, mock_jwt_user) -> None:
        # Swap to the non-admin user fixture; the autouse setup_app_admin_auth
        # fixture restores admin auth (clears overrides) on teardown, so no
        # manual reset is needed.
        app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
        for path in [
            "/admin/memory/abc/overview",
            "/admin/memory/abc/entities",
            "/admin/memory/abc/facts",
            "/admin/memory/abc/communities",
            "/admin/memory/abc/graph",
        ]:
            resp = client.get(path)
            assert resp.status_code == 403, path
        resp = client.post("/admin/memory/abc/communities/rebuild")
        assert resp.status_code == 403


class TestMemoryHealth:
    """``GET /admin/memory/health``: can memory save and search right now."""

    @staticmethod
    def _probe(status: str, message: str | None = None) -> MagicMock:
        return MagicMock(status=status, message=message)

    def _get(self, *, database=None, embedder=None, llm=None):
        embedder = embedder or self._probe("ok")
        extractor = llm if llm is not None else self._probe("ok")
        if isinstance(extractor, str):
            extractor = self._probe("missing_key", extractor)
        with (
            patch(f"{_MOCK_MODULE}.probe_database", AsyncMock(return_value=database)),
            patch(f"{_MOCK_MODULE}.probe_embedder", AsyncMock(return_value=embedder)),
            patch(f"{_MOCK_MODULE}.probe_llm", AsyncMock(return_value=extractor)),
        ):
            return client.get("/admin/memory/health")

    def test_everything_working_is_healthy(self):
        response = self._get()

        assert response.status_code == 200
        body = response.json()
        assert body["healthy"] is True
        assert [c["ok"] for c in body["checks"]] == [True, True, True]

    def test_a_missing_embeddings_key_is_unhealthy_and_named(self):
        response = self._get(embedder=self._probe("missing_key", "Set OPENAI_API_KEY"))

        body = response.json()
        assert body["healthy"] is False
        embeddings = next(c for c in body["checks"] if c["name"].startswith("Embed"))
        assert embeddings == {
            "name": embeddings["name"],
            "ok": False,
            "message": "Set OPENAI_API_KEY",
        }

    def test_a_down_database_is_unhealthy(self):
        body = self._get(database="FalkorDB did not answer").json()

        assert body["healthy"] is False
        assert body["checks"][0]["message"] == "FalkorDB did not answer"

    def test_a_missing_extraction_key_is_unhealthy(self):
        body = self._get(llm="Set OPEN_ROUTER_API_KEY").json()

        assert body["healthy"] is False
        assert body["checks"][2]["message"] == "Set OPEN_ROUTER_API_KEY"

    def test_refresh_asks_the_probes_to_skip_their_cache(self):
        embedder = AsyncMock(return_value=self._probe("ok"))
        extractor = AsyncMock(return_value=self._probe("ok"))
        with (
            patch(f"{_MOCK_MODULE}.probe_database", AsyncMock(return_value=None)),
            patch(f"{_MOCK_MODULE}.probe_embedder", embedder),
            patch(f"{_MOCK_MODULE}.probe_llm", extractor),
        ):
            response = client.get("/admin/memory/health?refresh=true")

        assert response.status_code == 200
        embedder.assert_awaited_once_with(force=True)
        extractor.assert_awaited_once_with(force=True)
