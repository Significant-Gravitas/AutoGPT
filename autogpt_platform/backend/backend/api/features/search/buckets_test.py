"""Narrowing ``/api/search/global`` to some of its buckets with ``types``, each
bucket searched in the organization and team the request names."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.search import routes, service
from backend.api.features.search.model import GlobalSearchResponse, SearchResultItem

app = fastapi.FastAPI()
app.include_router(routes.router)
client = fastapi.testclient.TestClient(app)

_FILE = SearchResultItem(id="f1", type="workspace_file", title="report.pdf")
_CHAT = SearchResultItem(id="c1", type="chat_session", title="Report chat")
_AGENT = SearchResultItem(id="a1", type="library_agent", title="Reporter")

# The organization and team `mock_jwt_user`'s request names.
ORG, TEAM = "test-org", "test-team"


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def allow_live_scope(mocker: pytest_mock.MockerFixture):
    """These tests pin the buckets, not the live tenancy barrier, which reads
    memberships in a database transaction."""

    @asynccontextmanager
    async def allowed(*_args, **_kwargs):
        yield True

    mocker.patch("backend.api.live_auth.live_resource_permission_barrier", allowed)


@pytest.fixture
def buckets(mocker: pytest_mock.MockerFixture) -> dict[str, AsyncMock]:
    mocker.patch.object(routes, "enforce_entitlement", AsyncMock())
    mocker.patch.object(routes, "enforce_global_search_rate_limit", AsyncMock())
    return {
        "library agents": mocker.patch.object(
            service, "_library_agents_bucket", AsyncMock(return_value=[_AGENT])
        ),
        "store agents": mocker.patch.object(
            service, "_search_bucket", AsyncMock(return_value=[])
        ),
        "files": mocker.patch.object(
            service, "_files_bucket", AsyncMock(return_value=[_FILE])
        ),
        "chats": mocker.patch.object(
            service, "_chats_bucket", AsyncMock(return_value=[_CHAT])
        ),
    }


def test_files_only_search_reads_no_other_bucket(
    buckets: dict[str, AsyncMock], test_user_id: str
):
    response = client.get("/global", params={"q": "report", "types": "files"})

    assert response.status_code == 200
    body = GlobalSearchResponse.model_validate(response.json())
    assert [item.id for item in body.files] == ["f1"]
    assert body.agents == [] and body.chats == []
    buckets["files"].assert_awaited_once_with(
        test_user_id, ORG, TEAM, 4, query="report"
    )
    buckets["library agents"].assert_not_awaited()
    buckets["store agents"].assert_not_awaited()
    buckets["chats"].assert_not_awaited()


def test_repeated_types_search_each_named_bucket(
    buckets: dict[str, AsyncMock], test_user_id: str
):
    response = client.get(
        "/global", params=[("q", "report"), ("types", "files"), ("types", "chats")]
    )

    assert response.status_code == 200
    body = GlobalSearchResponse.model_validate(response.json())
    assert [item.id for item in body.files] == ["f1"]
    assert [item.id for item in body.chats] == ["c1"]
    assert body.agents == []
    buckets["chats"].assert_awaited_once_with(
        test_user_id, ORG, TEAM, 4, query="report"
    )
    buckets["library agents"].assert_not_awaited()
    buckets["store agents"].assert_not_awaited()


def test_no_types_searches_every_bucket(
    buckets: dict[str, AsyncMock], test_user_id: str
):
    response = client.get("/global", params={"q": "report"})

    body = GlobalSearchResponse.model_validate(response.json())
    assert [item.id for item in body.agents] == ["a1"]
    assert [item.id for item in body.files] == ["f1"]
    assert [item.id for item in body.chats] == ["c1"]
    buckets["library agents"].assert_awaited_once_with(
        "report", test_user_id, ORG, TEAM, 4
    )


def test_unknown_type_is_refused(buckets: dict[str, AsyncMock]):
    response = client.get("/global", params={"q": "report", "types": "people"})

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_recent_listing_keeps_only_the_named_buckets(
    mocker: pytest_mock.MockerFixture,
):
    recent = GlobalSearchResponse(agents=[_AGENT], files=[_FILE], chats=[_CHAT])
    cached = mocker.patch.object(
        service, "_cached_recent_buckets", AsyncMock(return_value=recent)
    )

    result = await service.global_search(
        query="",
        user_id="u1",
        organization_id="org-1",
        team_id="team-1",
        buckets=frozenset({"chats"}),
    )

    assert [item.id for item in result.chats] == ["c1"]
    assert result.agents == [] and result.files == []
    cached.assert_awaited_once_with("u1", "org-1", "team-1", 4)
