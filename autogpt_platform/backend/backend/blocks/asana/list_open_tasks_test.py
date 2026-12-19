"""List Tasks' open tasks stay open-only: Asana can still return a task
completed in the last second, marked completed, so the client drops it."""

from backend.blocks.asana._api_test import _client, _response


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
