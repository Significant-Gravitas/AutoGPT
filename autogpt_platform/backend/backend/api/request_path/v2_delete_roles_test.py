"""A v2 key deletes a run, a library folder or a preset as the web app lets
its owner delete it, where the item lives, end to end through the real app:
a member whose role in the team can't delete it there gets the same refusal
through their key, the team's admin deletes it, and an admin being taken out
of the team, their membership suspended as a removal's first step leaves it,
is refused, by the delete's own check under the scope's locks when that
happens after the delete found the item.
"""

import asyncio
from collections.abc import AsyncIterator
from types import ModuleType

import httpx
import pytest
import pytest_asyncio

from backend.api.external.v2 import runs as v2_runs
from backend.api.external.v2.library import folders as v2_folders
from backend.api.external.v2.library import presets as v2_presets
from backend.api.request_path.conftest import LOCK_WAIT, Accounts
from backend.api.request_path.v2_delete_scene import KINDS, Kind, MakeScene, scenes
from backend.data.tenancy import TEAM_ROLE_REFUSAL

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> AsyncIterator[MakeScene]:
    async with scenes(accounts) as make:
        yield make


@pytest.mark.parametrize("kind", KINDS)
async def test_a_member_who_cant_delete_it_in_the_web_app_cant_with_their_key(
    api: httpx.AsyncClient, scene: MakeScene, kind: Kind
):
    member = await scene(kind, team_admin=False)

    in_the_web_app = await member.delete_in_the_web_app(api)
    with_the_key = await member.delete_with_the_key(api)

    assert (in_the_web_app.status_code, in_the_web_app.json()["detail"]) == (
        403,
        TEAM_ROLE_REFUSAL,
    )
    assert (with_the_key.status_code, with_the_key.json()["error"]["message"]) == (
        403,
        TEAM_ROLE_REFUSAL,
    ), with_the_key.text
    assert await member.still_there()


@pytest.mark.parametrize("kind", KINDS)
async def test_the_teams_admin_deletes_it_with_their_key(
    api: httpx.AsyncClient, scene: MakeScene, kind: Kind
):
    admin = await scene(kind, team_admin=True)

    with_the_key = await admin.delete_with_the_key(api)

    assert with_the_key.status_code == 204, with_the_key.text
    assert not await admin.still_there()


# A run or a folder in a team its owner isn't active in isn't reached at all,
# as the web app's lists leave it out; a preset is, and the delete's own check
# refuses it.
SUSPENDED_ANSWER: dict[Kind, int] = {"run": 404, "folder": 404, "preset": 403}


@pytest.mark.parametrize("kind", KINDS)
async def test_an_admin_being_taken_out_of_the_team_cant_delete_it_with_their_key(
    api: httpx.AsyncClient, scene: MakeScene, kind: Kind
):
    leaving = await scene(kind, team_admin=True)
    await leaving.suspend_in_squad()

    with_the_key = await leaving.delete_with_the_key(api)

    assert with_the_key.status_code == SUSPENDED_ANSWER[kind], with_the_key.text
    assert await leaving.still_there()


# Where each delete finds its item, before its check where the item lives.
LOOKUPS: dict[Kind, tuple[ModuleType, str]] = {
    "run": (v2_runs, "_assert_own_run_in_tenant"),
    "folder": (v2_folders, "folder_in_tenant"),
    "preset": (v2_presets, "_preset_in_tenant"),
}


@pytest.mark.parametrize("kind", KINDS)
async def test_an_admin_taken_out_after_the_lookup_is_refused_by_the_deletes_check(
    api: httpx.AsyncClient,
    scene: MakeScene,
    kind: Kind,
    monkeypatch: pytest.MonkeyPatch,
):
    """The delete finds the item while its admin is still in the team, and
    they are taken out before its check: the check, under the scope's locks,
    sees their place there gone and refuses, so nothing is deleted."""
    leaving = await scene(kind, team_admin=True)
    module, name = LOOKUPS[kind]
    find = getattr(module, name)

    async def found_then_taken_out(*args, **kwargs):
        item = await find(*args, **kwargs)
        await leaving.suspend_in_squad()
        return item

    monkeypatch.setattr(module, name, found_then_taken_out)

    with_the_key = await asyncio.wait_for(leaving.delete_with_the_key(api), LOCK_WAIT)

    assert (with_the_key.status_code, with_the_key.json()["error"]["message"]) == (
        403,
        "Resource scope is inactive",
    ), with_the_key.text
    assert await leaving.still_there()
