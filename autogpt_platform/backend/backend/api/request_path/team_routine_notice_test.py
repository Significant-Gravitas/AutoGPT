"""What a routine of a team's expert may use and where it runs can be read before
somebody agrees to it, through the real app and Postgres."""

from typing import Any

import httpx
import pytest

from backend.api.features.experts import team_expert_routines
from backend.api.request_path.team_expert_routines_test import (
    _add,
    _change,
    _list,
    _path,
    _rows,
)
from backend.api.request_path.team_experts_test import (
    Scene,
    _audited,
    _hire,
    organizations_on,
    scene,
)
from backend.api.request_path.team_routine_turns_test import _connection, _give
from backend.data.db import prisma

__all__ = ["organizations_on", "scene"]

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_the_notice_can_be_read_before_agreeing_to_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Word for word what switching it on, or adding or changing it, then answers."""
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    mail, notes = [await _connection(scene, name) for name in ("Mail", "Notes")]
    await _give(expert_id, mail, notes)
    routine_id = (await _add(api, scene, expert_id)).json()["id"]
    before, audited = await _rows(expert_id), await _audited(expert_id)

    async def notice(**asked: Any) -> httpx.Response:
        return await api.post(
            _path(scene, expert_id, "/notice"),
            json=asked,
            headers=scene.headers(scene.lead),
        )

    as_it_is = (await notice(routine_id=routine_id)).json()
    kept = as_it_is["notice"]
    picked = (await notice(routine_id=routine_id, connection_ids=[mail])).json()
    new = (
        await notice(prompt="Read https://example.com/a", connection_ids=[notes])
    ).json()
    assert "It may use no connected account." in kept
    assert "It may use Mail (" in picked["notice"] and "Notes" not in picked["notice"]
    assert "It may use Notes (" in new["notice"]
    assert new["notice"].endswith("let it open https://example.com/a.")
    # In parts, with the names that the team, the expert and its organization have. It
    # was hired with a workflow.
    org = await prisma.organization.find_unique_or_raise(where={"id": scene.org_id})
    team = await prisma.team.find_unique_or_raise(where={"id": scene.squad})
    everyone = f"Everyone in {team.name} who can use Ada can open its runs and read"
    assert _parts(as_it_is) == {
        "usage": f"It runs on your usage in {org.name}.",
        "readers": f"{everyone} every step.",
        "connections": "It uses no connection. It can search the web and open pages, and "
        "it sends and changes nothing.",
        "workflows": "A workflow it starts runs as it was built, and may use the web.",
    }
    assert list(_parts(new)) == [
        "usage",
        "readers",
        "connections",
        "crossing",
        "workflows",
        "addresses",
    ]
    assert _parts(new)["readers"] == (
        f"{everyone} every step, also what it read from a connection."
    )
    assert _parts(new)["addresses"] == (
        "Its instructions name https://example.com/a, so it may open that page."
    )
    unknown = await notice(routine_id=routine_id, connection_ids=["somebody's"])
    assert unknown.status_code == 400
    assert team_expert_routines.NOT_THE_EXPERTS in unknown.json()["detail"]
    assert (await notice(routine_id="no-such")).status_code == 404
    assert (await _rows(expert_id), await _audited(expert_id)) == (before, audited)

    switched = await api.post(
        _path(scene, expert_id, f"/{routine_id}/enable"),
        json={"connection_ids": [mail]},
        headers=scene.headers(scene.lead),
    )
    assert switched.json()["notice"] == picked["notice"]
    assert switched.json()["notice_parts"] == picked["parts"]
    # And from now on it has that one, which a change of its words keeps.
    asked = {"routine_id": routine_id, "prompt": "Read https://example.com/b"}
    foreseen = (await notice(**asked)).json()
    changed = foreseen["notice"]
    await _change(api, scene, expert_id, routine_id, {"prompt": asked["prompt"]})
    [listed] = (await _list(api, scene, expert_id))["routines"]
    assert listed["notice"] == changed
    assert listed["notice_parts"] == foreseen["parts"]
    assert "Mail (" in changed
    assert changed.endswith("let it open https://example.com/b.")


async def test_whoever_cannot_switch_it_on_reads_no_notice(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    await _add(api, scene, expert_id)

    listed = await api.get(_path(scene, expert_id), headers=scene.headers(scene.member))

    [routine] = listed.json()["routines"]
    assert (routine["notice"], routine["notice_parts"]) == (None, None)


def _parts(answer: dict[str, Any]) -> dict[str, str]:
    return {part["about"]: part["text"] for part in answer["parts"]}
