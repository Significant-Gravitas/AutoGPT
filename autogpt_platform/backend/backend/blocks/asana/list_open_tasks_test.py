"""List Tasks' open tasks stay open-only: Asana can still return a task
completed in the last second, marked completed, so the client drops it."""

import itertools
from unittest.mock import AsyncMock

from backend.blocks.asana._api import MAX_PAGES, AsanaClient
from backend.blocks.asana._api_test import _client, _response
from backend.blocks.asana._config import TEST_CREDENTIALS


async def test_open_tasks_ask_for_asanas_now_keyword():
    client, request = _client(_response(200, {"data": []}))

    await client.list_tasks(project_id="201", include_completed=False, limit=10)

    assert request.await_args.kwargs["params"]["completed_since"] == "now"


async def test_a_completed_task_asana_lets_through_is_dropped():
    page = {
        "data": [
            {"gid": "1", "completed": False},
            {"gid": "2", "completed": True},
            {"gid": "3", "completed": False},
        ],
        "next_page": None,
    }
    client, _ = _client(_response(200, page))

    tasks = await client.list_tasks(section_id="301", include_completed=False, limit=2)

    assert [t.gid for t in tasks] == ["1", "3"]


async def test_completed_tasks_stay_when_asked_for():
    page = {"data": [{"gid": "1"}, {"gid": "2", "completed": True}], "next_page": None}
    client, request = _client(_response(200, page))

    tasks = await client.list_tasks(section_id="301", include_completed=True, limit=10)

    assert [t.gid for t in tasks] == ["1", "2"]
    assert "completed_since" not in request.await_args.kwargs["params"]


async def test_a_page_filtered_short_fetches_the_next_one():
    client, request = _client(
        _response(
            200,
            {
                "data": [{"gid": "1"}, {"gid": "2", "completed": True}],
                "next_page": {"offset": "o1"},
            },
        ),
        _response(200, {"data": [{"gid": "3"}], "next_page": None}),
    )

    tasks = await client.list_tasks(project_id="201", include_completed=False, limit=2)

    assert [t.gid for t in tasks] == ["1", "3"]
    first, second = (call.kwargs["params"] for call in request.await_args_list)
    assert first["limit"] == "2" and "offset" not in first
    assert second["limit"] == "1" and second["offset"] == "o1"


async def test_an_offset_asana_repeats_ends_the_list():
    page = {"data": [{"gid": "2", "completed": True}], "next_page": {"offset": "o1"}}
    client, request = _client(*[_response(200, page) for _ in range(5)])

    tasks = await client.list_tasks(project_id="201", include_completed=False, limit=10)

    assert tasks == []
    assert request.await_count == 2


async def test_pages_that_never_fill_stop_at_the_cap():
    served = itertools.count()

    def page(*_args, **_kwargs):
        n = next(served)
        assert n < 200, "the listing never stopped"
        return _response(
            200,
            {
                "data": [{"gid": "2", "completed": True}],
                "next_page": {"offset": f"o{n}"},
            },
        )

    client = AsanaClient(TEST_CREDENTIALS)
    client._requests.request = AsyncMock(side_effect=page)

    tasks = await client.list_tasks(project_id="201", include_completed=False, limit=10)

    assert tasks == []
    assert client._requests.request.await_count == MAX_PAGES
