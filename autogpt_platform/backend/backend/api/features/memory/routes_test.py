"""Tests for the user-facing memory routes (Settings → Memory)."""

from unittest.mock import AsyncMock, patch

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from redis.exceptions import ResponseError

from backend.api.features.experts.models import PROTECTED_SOUL_RULES, Expert
from backend.api.rest_api import app as rest_app
from backend.copilot.graphiti.client import derive_memory_group_id
from backend.copilot.graphiti.memory_model import (
    FORGET_BUSY_REASON,
    ForgetResult,
    MemoryForgetFailure,
)
from backend.copilot.graphiti.recall import live_fact_predicate
from backend.copilot.graphiti.recall_fake_redis import FakeRedis
from backend.copilot.graphiti.scope import MemoryScope

from .routes import router as memory_router

app = fastapi.FastAPI()
app.include_router(memory_router)

client = fastapi.testclient.TestClient(app)

# The app's own error handlers, for what a client sees when a route raises.
handled_app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
handled_app.include_router(memory_router)

# The erase runs in the shared graphiti helper, which opens its own driver.
_ERASE_OPEN_DRIVER = "backend.copilot.graphiti.erase.open_driver"
_NOTE_REDIS = "backend.copilot.graphiti.forget_marker.get_redis_async"
_MOCK_MODULE = "backend.api.features.memory.routes"

_EXPERT_ID = "11111111-2222-3333-4444-555555555555"


@pytest.fixture(autouse=True)
def note_redis():
    """The Redis an erase notes the forget in (``forget_marker.py``)."""
    redis = FakeRedis()
    with patch(_NOTE_REDIS, new=AsyncMock(return_value=redis)):
        yield redis


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user, test_user_id):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id=test_user_id,
        org_id="org-1",
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=True,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    with patch("backend.copilot.graphiti.scope_resolution.memory_db") as store:
        store.return_value.get_personal_memory_organization = AsyncMock(
            return_value="org-1"
        )
        yield
    app.dependency_overrides.clear()


def _driver_returning(*query_results) -> AsyncMock:
    driver = AsyncMock()
    driver.execute_query.side_effect = [(r, None, None) for r in query_results]
    driver.close = AsyncMock()
    return driver


def _expert(expert_id: str = _EXPERT_ID) -> Expert:
    return Expert(
        id=expert_id,
        name="Maria",
        avatar_url=None,
        role="Growth Marketer",
        tagline=None,
        bio=None,
        skills=[],
        identity="Growth expert.",
        voice_preferences="",
        boundaries="",
        protected_soul_rules=list(PROTECTED_SOUL_RULES),
        is_template=False,
        source_template_id=None,
        is_archived=False,
        workflows=[],
    )


class TestOverview:
    def test_returns_scope_counts(self) -> None:
        driver = _driver_returning([{"c": 12}], [{"c": 34}], [{"c": 5}])
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/memory/overview")
        assert resp.status_code == 200
        body = resp.json()
        assert body["expert_id"] is None
        assert body["facts"] == 12
        assert body["entities"] == 34
        assert body["episodes"] == 5
        driver.close.assert_awaited_once()

    def test_memory_is_available_without_a_flag_provider(self) -> None:
        driver = _driver_returning([{"c": 0}], [{"c": 0}], [{"c": 0}])
        with (
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver),
            patch(
                "backend.util.feature_flag.is_feature_enabled",
                new=AsyncMock(side_effect=RuntimeError("provider unavailable")),
            ) as flags,
        ):
            resp = client.get("/memory/overview")
        assert resp.status_code == 200
        flags.assert_not_called()

    def test_fact_count_only_counts_live_edges(self) -> None:
        """Counted with recall's own live-fact test, so the number shown is
        the number of facts the assistant can still recall."""
        driver = _driver_returning([{"c": 0}], [{"c": 0}], [{"c": 0}])
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            client.get("/memory/overview")
        fact_query = driver.execute_query.await_args_list[0].args[0]
        assert live_fact_predicate("e") in fact_query

    def test_episode_count_leaves_out_hard_forget_tombstones(self) -> None:
        driver = _driver_returning([{"c": 0}], [{"c": 0}], [{"c": 0}])
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            client.get("/memory/overview")
        episode_query = driver.execute_query.await_args_list[2].args[0]
        assert "MATCH (n:Episodic) WHERE n.hard_deleted_at IS NULL" in episode_query


class TestListFacts:
    def test_maps_rows_to_facts(self) -> None:
        driver = _driver_returning(
            [
                {
                    "uuid": "edge-1",
                    "fact": "Prefers Monday summaries",
                    "name": "prefers",
                    "source": "User",
                    "target": "Monday summaries",
                    "created_at": "2026-08-16T00:00:00Z",
                }
            ]
        )
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/memory/facts?limit=5")
        assert resp.status_code == 200
        body = resp.json()
        assert body["expert_id"] is None
        assert body["items"][0]["uuid"] == "edge-1"
        assert body["items"][0]["fact"] == "Prefers Monday summaries"
        query = driver.execute_query.await_args_list[0].args[0]
        assert live_fact_predicate("e") in query
        assert "ORDER BY e.created_at DESC" in query

    def test_missing_graph_is_empty_list(self) -> None:
        driver = AsyncMock()
        driver.execute_query.side_effect = ResponseError("no such graph")
        driver.close = AsyncMock()
        with patch(f"{_MOCK_MODULE}.open_driver", return_value=driver):
            resp = client.get("/memory/facts")
        assert resp.status_code == 200
        assert resp.json()["items"] == []

    def test_expert_scope_uses_expert_group(self, test_user_id) -> None:
        driver = _driver_returning([])
        opened: list[str] = []

        def open_driver(scope):
            opened.append(scope.group_id)
            return driver

        with (
            patch(f"{_MOCK_MODULE}.open_driver", side_effect=open_driver),
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert()),
            ) as get_expert,
        ):
            resp = client.get(f"/memory/experts/{_EXPERT_ID}/facts")
        assert resp.status_code == 200
        assert resp.json()["expert_id"] == _EXPERT_ID
        assert opened == [derive_memory_group_id(test_user_id, _EXPERT_ID)]
        get_expert.assert_awaited_once_with(
            test_user_id, _EXPERT_ID, include_workflows=False
        )

    def test_unknown_expert_is_404(self) -> None:
        with patch(
            f"{_MOCK_MODULE}.experts_db.get_expert",
            new=AsyncMock(return_value=None),
        ):
            resp = client.get(f"/memory/experts/{_EXPERT_ID}/facts")
        assert resp.status_code == 404


class TestForgetFact:
    """The settings forget is the chat tool's soft ``retract`` (its Cypher is
    pinned in ``graphiti/recall_forget_test.py``)."""

    def test_retracts_matching_edge(self, test_user_id) -> None:
        retract = AsyncMock(return_value=ForgetResult(deleted=["edge-1"]))
        with patch(f"{_MOCK_MODULE}.retract", retract):
            resp = client.delete("/memory/facts/edge-1")
        assert resp.status_code == 200
        assert resp.json() == {
            "uuid": "edge-1",
            "forgotten": True,
            "derived_forgotten": 0,
            "resumed": False,
        }
        retract.assert_awaited_once_with(MemoryScope.for_user(test_user_id), ["edge-1"])

    def test_counts_the_facts_derived_from_it(self) -> None:
        """The dream's facts derived from the forgotten one were retracted
        with it (``graphiti/recall_cascade.py``); the page is told how many."""
        result = ForgetResult(deleted=["edge-1"], derived=["d1", "d2", "d3"])
        with patch(f"{_MOCK_MODULE}.retract", AsyncMock(return_value=result)):
            resp = client.delete("/memory/facts/edge-1")
        assert resp.status_code == 200
        assert resp.json()["derived_forgotten"] == 3

    def test_derived_facts_left_for_another_forget_is_500(self) -> None:
        """The forget stopped at its bound with derived facts still live: not
        reported as done, and forgetting again continues."""
        failure = MemoryForgetFailure.derived_left("edge-1")
        result = ForgetResult(deleted=["edge-1"], derived=["d1"], failures=[failure])
        with patch(f"{_MOCK_MODULE}.retract", AsyncMock(return_value=result)):
            resp = client.delete("/memory/facts/edge-1")
        assert resp.status_code == 500
        assert "try again" in resp.json()["detail"]

    def test_a_fact_already_erased_whose_cascade_resumed_is_forgotten(self) -> None:
        """An earlier hard forget purged it before its cascade finished; this
        forget went on with the cascade (``graphiti/recall_forget.py``)."""
        result = ForgetResult(resumed=["edge-1"], derived=["d1", "d2"])
        with patch(f"{_MOCK_MODULE}.retract", AsyncMock(return_value=result)):
            resp = client.delete("/memory/facts/edge-1")
        assert resp.status_code == 200
        assert resp.json() == {
            "uuid": "edge-1",
            "forgotten": True,
            "derived_forgotten": 2,
            "resumed": True,
        }

    def test_no_match_is_404(self) -> None:
        result = ForgetResult(failures=[MemoryForgetFailure.no_match("edge-unknown")])
        with patch(f"{_MOCK_MODULE}.retract", AsyncMock(return_value=result)):
            resp = client.delete("/memory/facts/edge-unknown")
        assert resp.status_code == 404

    def test_query_error_is_500_not_404(self) -> None:
        failure = MemoryForgetFailure.query_error("edge-1", RuntimeError("down"))
        result = ForgetResult(failures=[failure])
        with patch(f"{_MOCK_MODULE}.retract", AsyncMock(return_value=result)):
            resp = client.delete("/memory/facts/edge-1")
        assert resp.status_code == 500

    def test_failed_clean_up_is_500_not_success(self) -> None:
        """Retracted, but the episode redaction did not land. Recall hides
        the text regardless; the page still must not show a finished forget,
        and a retry finishes it."""
        failure = MemoryForgetFailure.cleanup_error("edge-1", RuntimeError("down"))
        result = ForgetResult(deleted=["edge-1"], failures=[failure])
        with patch(f"{_MOCK_MODULE}.retract", AsyncMock(return_value=result)):
            resp = client.delete("/memory/facts/edge-1")
        assert resp.status_code == 500
        assert "try again" in resp.json()["detail"]

    def test_memory_being_written_is_409_and_nothing_forgotten(self) -> None:
        """An ingestion held the graph's write lock for the whole wait: the
        forget wrote nothing, and the page can try again."""
        result = ForgetResult(failures=[MemoryForgetFailure.busy("edge-1")])
        with patch(f"{_MOCK_MODULE}.retract", AsyncMock(return_value=result)):
            resp = client.delete("/memory/facts/edge-1")
        assert resp.status_code == 409
        assert resp.json()["detail"] == FORGET_BUSY_REASON

    def test_expert_forget_uses_expert_scope(self, test_user_id) -> None:
        retract = AsyncMock(return_value=ForgetResult(deleted=["edge-1"]))
        with (
            patch(f"{_MOCK_MODULE}.retract", retract),
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert()),
            ),
        ):
            resp = client.delete(f"/memory/experts/{_EXPERT_ID}/facts/edge-1")
        assert resp.status_code == 200
        retract.assert_awaited_once_with(
            MemoryScope.for_expert(test_user_id, _EXPERT_ID), ["edge-1"]
        )


class TestEraseScope:
    @pytest.fixture(autouse=True)
    def clear_understanding(self):
        with patch(
            f"{_MOCK_MODULE}.clear_business_understanding",
            new=AsyncMock(return_value=True),
        ) as clear:
            yield clear

    def test_account_erase_also_forgets_the_understanding(
        self, clear_understanding, test_user_id
    ) -> None:
        driver = _driver_returning([{"c": 2}], [])
        with patch(_ERASE_OPEN_DRIVER, return_value=driver):
            resp = client.delete("/memory")
        assert resp.status_code == 200
        clear_understanding.assert_awaited_once_with(test_user_id)

    def test_expert_erase_keeps_the_understanding(self, clear_understanding) -> None:
        driver = _driver_returning([{"c": 3}], [])
        with (
            patch(_ERASE_OPEN_DRIVER, return_value=driver),
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert()),
            ),
        ):
            resp = client.delete(f"/memory/experts/{_EXPERT_ID}")
        assert resp.status_code == 200
        clear_understanding.assert_not_awaited()

    def test_erases_all_nodes(self) -> None:
        driver = _driver_returning([{"c": 214}], [])
        with patch(_ERASE_OPEN_DRIVER, return_value=driver):
            resp = client.delete("/memory")
        assert resp.status_code == 200
        body = resp.json()
        assert body["erased"] is True
        assert body["deleted_nodes"] == 214
        wipe_query = driver.execute_query.await_args_list[1].args[0]
        assert "DETACH DELETE" in wipe_query

    def test_empty_scope_never_touches_graph(self) -> None:
        driver = AsyncMock()
        driver.execute_query.side_effect = ResponseError("no such graph")
        driver.close = AsyncMock()
        with patch(_ERASE_OPEN_DRIVER, return_value=driver):
            resp = client.delete("/memory")
        assert resp.status_code == 200
        assert resp.json()["deleted_nodes"] == 0
        assert driver.execute_query.await_count == 1

    def test_expert_erase_resolves_ownership(self, test_user_id) -> None:
        driver = _driver_returning([{"c": 3}], [])
        with (
            patch(_ERASE_OPEN_DRIVER, return_value=driver),
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert()),
            ) as get_expert,
        ):
            resp = client.delete(f"/memory/experts/{_EXPERT_ID}")
        assert resp.status_code == 200
        assert resp.json()["expert_id"] == _EXPERT_ID
        get_expert.assert_awaited_once_with(
            test_user_id, _EXPERT_ID, include_workflows=False
        )

    @pytest.mark.parametrize(
        "path", ["/memory", f"/memory/experts/{_EXPERT_ID}"], ids=["account", "expert"]
    )
    def test_an_erase_is_recorded_as_running_until_the_graph_is_gone(
        self, path, test_user_id, note_redis
    ) -> None:
        """No chat keeps a recalled block while the erase runs, and afterwards
        only one sent well after it ended (``forget_marker.py``)."""
        key = f"copilot:memory-forgets:{test_user_id}"
        recorded_during: list[list[str]] = []
        answers = [[{"c": 2}], []]

        async def query(cypher: str, **params: object):
            recorded_during.append(_kinds(note_redis.sets.get(key, set())))
            return answers.pop(0), None, None

        driver = AsyncMock()
        driver.execute_query.side_effect = query
        with (
            patch(_ERASE_OPEN_DRIVER, return_value=driver),
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert",
                new=AsyncMock(return_value=_expert()),
            ),
        ):
            resp = client.delete(path)
        assert resp.status_code == 200
        assert recorded_during == [["running"], ["running"]]
        assert _kinds(note_redis.sets[key]) == ["ended"]

    def test_an_erase_whose_forget_cannot_be_noted_answers_503_and_erases_nothing(
        self,
    ) -> None:
        driver = _driver_returning([{"c": 2}], [])
        down = AsyncMock(side_effect=ConnectionError("redis down"))
        handled_app.dependency_overrides.update(app.dependency_overrides)
        try:
            with (
                patch(_ERASE_OPEN_DRIVER, return_value=driver),
                patch(_NOTE_REDIS, new=down),
            ):
                resp = fastapi.testclient.TestClient(handled_app).delete("/memory")
        finally:
            handled_app.dependency_overrides.clear()
        assert resp.status_code == 503
        driver.execute_query.assert_not_awaited()


class TestOrganizationIsolation:
    def test_request_org_selects_private_memory_and_mutations(self):
        context = app.dependency_overrides[get_request_context]()
        driver = _driver_returning([])
        retract = AsyncMock(return_value=ForgetResult(deleted=["same-id"]))
        with (
            patch(f"{_MOCK_MODULE}.open_driver", return_value=driver) as opened,
            patch(f"{_MOCK_MODULE}.retract", retract),
        ):
            app.dependency_overrides[get_request_context] = lambda: RequestContext(
                **{**vars(context), "org_id": "org-business"}
            )
            business = MemoryScope.build(
                context.user_id, organization_id="org-business"
            )
            assert client.get("/memory/facts").status_code == 200
            assert opened.call_args.args[0] == business
            assert client.delete("/memory/facts/same-id").status_code == 200
            retract.assert_awaited_once_with(business, ["same-id"])

    def test_expert_from_another_org_is_not_readable(self):
        expert = _expert().model_copy(update={"organization_id": "org-business"})
        with (
            patch(
                f"{_MOCK_MODULE}.experts_db.get_expert", AsyncMock(return_value=expert)
            ),
            patch(f"{_MOCK_MODULE}.open_driver") as opened,
        ):
            assert client.get(f"/memory/experts/{_EXPERT_ID}/facts").status_code == 404
            opened.assert_not_called()


def _kinds(record: set[str]) -> list[str]:
    return sorted(member.split("|")[0] for member in record)
