"""Builder routes: pagination bounds (#15277) and the batch block lookup."""

from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.dependencies import (
    get_request_context,
    get_user_id,
    requires_user,
)
from autogpt_libs.auth.models import RequestContext

from backend.api.features.builder import model as builder_model
from backend.api.features.builder import routes as builder_routes
from backend.blocks import load_all_blocks
from backend.blocks.basic import StoreValueBlock
from backend.blocks.collections import AddToCollectionBlock
from backend.util.models import Pagination

app = fastapi.FastAPI()
app.include_router(builder_routes.router)
app.dependency_overrides[requires_user] = lambda: None
app.dependency_overrides[get_user_id] = lambda: "test-user"
app.dependency_overrides[get_request_context] = lambda: RequestContext(
    user_id="test-user",
    org_id="test-org",
    team_id=None,
    is_org_owner=True,
    is_org_admin=True,
    is_org_billing_manager=False,
    is_team_admin=True,
    is_team_billing_manager=False,
    seat_status="ACTIVE",
)
client = fastapi.testclient.TestClient(app)

ROUTES = ["/blocks", "/providers", "/search"]
BAD_PARAMS = [
    {"page_size": 0},
    {"page_size": -5},
    {"page_size": builder_routes.MAX_PAGE_SIZE + 1},
    {"page": 0},
    {"page": -1},
]


def _pagination(page: int = 1, page_size: int = 50) -> Pagination:
    return Pagination(
        total_items=0, total_pages=0, current_page=page, page_size=page_size
    )


@pytest.fixture
def mock_db(mocker):
    mocker.patch.object(
        builder_routes.builder_db,
        "get_blocks",
        MagicMock(
            return_value=builder_model.BlockResponse(
                blocks=[], pagination=_pagination()
            )
        ),
    )
    mocker.patch.object(
        builder_routes.builder_db,
        "get_providers",
        MagicMock(
            return_value=builder_model.ProviderResponse(
                providers=[], pagination=_pagination()
            )
        ),
    )
    mocker.patch.object(
        builder_routes.builder_db,
        "get_sorted_search_results",
        AsyncMock(return_value=MagicMock(items=[], total_items={})),
    )
    mocker.patch.object(
        builder_routes.builder_db,
        "update_search",
        AsyncMock(return_value="search-id"),
    )


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("params", BAD_PARAMS)
def test_out_of_range_pagination_is_422(mock_db, route, params):
    response = client.get(route, params=params)
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("route", ROUTES)
def test_default_pagination_still_ok(mock_db, route):
    response = client.get(route)
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("route", ROUTES)
def test_max_page_size_is_accepted(mock_db, route):
    response = client.get(
        route, params={"page": 1, "page_size": builder_routes.MAX_PAGE_SIZE}
    )
    assert response.status_code == 200, response.text


def test_blocks_batch_answers_in_request_order():
    """Ids asked for out of registry order come back in request order: a repeated
    id once per ask, an unknown id left out."""
    registry = load_all_blocks()
    registered_ids = list(registry)
    first = registered_ids[0]
    middle = registered_ids[len(registered_ids) // 2]
    last = registered_ids[-1]
    unknown = "00000000-0000-4000-8000-000000000000"
    assert unknown not in registry

    response = client.get(
        "/blocks/batch",
        params={"block_ids": [last, first, unknown, middle, last]},
    )

    assert response.status_code == 200, response.text
    assert response.json() == [
        registry[block_id]().get_info().model_dump(mode="json")
        for block_id in [last, first, middle, last]
    ]


@pytest.mark.parametrize("flag_on", [True, False])
def test_the_block_menu_offers_a_flagged_block_only_while_its_flag_is_on(
    mocker, flag_on: bool
):
    flagged, plain = AddToCollectionBlock(), StoreValueBlock()
    builder_db = builder_routes.builder_db
    mocker.patch.object(
        builder_db,
        "load_all_blocks",
        return_value={block.id: type(block) for block in (flagged, plain)},
    )
    mocker.patch.object(
        builder_db,
        "get_suggested_blocks",
        AsyncMock(return_value=[flagged.get_info(), plain.get_info()]),
    )
    mocker.patch.object(builder_db, "get_recent_searches", AsyncMock(return_value=[]))
    mocker.patch(
        "backend.util.feature_flag.is_feature_enabled",
        AsyncMock(return_value=flag_on),
    )

    offered = {
        "categories": [
            block["id"]
            for category in client.get("/categories").json()
            for block in category["blocks"]
        ],
        "blocks": [block["id"] for block in client.get("/blocks").json()["blocks"]],
        "suggestions": [
            block["id"] for block in client.get("/suggestions").json()["top_blocks"]
        ],
    }

    for surface, ids in offered.items():
        assert plain.id in ids, surface
        assert (flagged.id in ids) is flag_on, surface
