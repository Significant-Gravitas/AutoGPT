"""A member's removal and a v2 delete of their run, library folder or preset,
end to end through the real app: the delete holds the scope's locks until it
is done, so a removal waits for a delete already under way; and a preset's
webhook is deregistered once they are let go, by a v2 key's delete and the
web app's alike, so the removal never waits on the webhook's provider.
"""

import asyncio
from collections.abc import AsyncIterator
from types import ModuleType

import httpx
import pytest
import pytest_asyncio

from backend.api.features.library import db as library_db
from backend.api.features.library import triggers
from backend.api.request_path.conftest import Accounts, waiting_on
from backend.api.request_path.v2_delete_scene import (
    KINDS,
    Kind,
    MakeScene,
    Scene,
    scenes,
)
from backend.data import execution as execution_db
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")

# Far above anything here takes, so a wrong answer fails rather than hangs.
WAIT = 20

# The write each delete makes under the scope's locks.
DELETES: dict[Kind, tuple[ModuleType, str]] = {
    "run": (execution_db, "delete_graph_execution"),
    "folder": (library_db, "delete_folder"),
    "preset": (triggers, "delete_preset_detaching_webhook"),
}


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> AsyncIterator[MakeScene]:
    async with scenes(accounts) as make:
        yield make


@pytest.mark.parametrize("kind", KINDS)
async def test_a_removal_waits_for_a_delete_under_way(
    api: httpx.AsyncClient,
    scene: MakeScene,
    kind: Kind,
    monkeypatch: pytest.MonkeyPatch,
):
    admin = await scene(kind, team_admin=True)
    deleting, release = asyncio.Event(), asyncio.Event()
    module, name = DELETES[kind]
    delete = getattr(module, name)

    async def held_delete(*args, **kwargs):
        deleting.set()
        await release.wait()
        return await delete(*args, **kwargs)

    monkeypatch.setattr(module, name, held_delete)
    request = asyncio.create_task(admin.delete_with_the_key(api))
    try:
        await asyncio.wait_for(deleting.wait(), WAIT)
    except TimeoutError:
        release.set()
        response = await asyncio.wait_for(request, WAIT)
        raise AssertionError(f"The delete never reached its write: {response.text}")
    removal = asyncio.create_task(admin.suspend_in_squad())
    waited = await _waits_for_the_callers_lock(admin, removal)
    release.set()
    response = await asyncio.wait_for(request, WAIT)
    await asyncio.wait_for(removal, WAIT)

    assert (waited, response.status_code, await admin.still_there()) == (
        True,
        204,
        False,
    ), response.text


@pytest.mark.parametrize("deleted", ["with the key", "in the web app"])
async def test_a_removal_doesnt_wait_for_a_presets_webhook_to_be_deregistered(
    api: httpx.AsyncClient,
    scene: MakeScene,
    monkeypatch: pytest.MonkeyPatch,
    deleted: str,
):
    admin = await scene("preset", team_admin=True, webhook=True)
    delete = (
        admin.delete_with_the_key
        if deleted == "with the key"
        else admin.delete_in_the_web_app
    )
    pruning, release = asyncio.Event(), asyncio.Event()
    pruned: list[str] = []

    # Deregistering calls the webhook's provider: held here, as a slow one is.
    async def held_prune(_user_id: str, webhook_id: str) -> None:
        pruning.set()
        await release.wait()
        pruned.append(webhook_id)

    monkeypatch.setattr(triggers, "_prune_dangling_webhook", held_prune)
    request = asyncio.create_task(delete(api))
    try:
        await asyncio.wait_for(pruning.wait(), WAIT)
    except TimeoutError:
        release.set()
        response = await asyncio.wait_for(request, WAIT)
        raise AssertionError(f"The webhook was never deregistered: {response.text}")
    removal = asyncio.create_task(admin.suspend_in_squad())
    waited = await _waits_for_the_callers_lock(admin, removal)
    release.set()
    response = await asyncio.wait_for(request, WAIT)
    await asyncio.wait_for(removal, WAIT)

    assert (waited, response.status_code, len(pruned)) == (False, 204, 1), response.text
    assert not await admin.still_there()


async def _waits_for_the_callers_lock(scene: Scene, removal: asyncio.Task) -> bool:
    """Whether *removal* waits for the caller's lock in the organization, one
    the delete holds: Postgres shows it asked for and not granted. Had it gone
    through, it is done first."""
    blocked = asyncio.create_task(
        waiting_on([f"tenancy:org-user:{scene.org_id}:{scene.caller.user_id}"])
    )
    try:
        done, _ = await asyncio.wait(
            {removal, blocked}, timeout=WAIT, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        await cancel_left_running(blocked)
    return blocked in done and removal not in done
