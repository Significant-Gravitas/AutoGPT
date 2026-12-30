"""A member's removal and a v2 delete of their run, library folder or preset,
end to end through the real app: the delete holds the scope's locks until it
is done, so a removal waits for a delete already under way; and a preset's
webhook is deregistered once they are let go, by a v2 key's delete and the
web app's alike, and whether or not the delete then failed, so the removal
never waits on the webhook's provider.
"""

from collections.abc import AsyncIterator
from types import ModuleType

import httpx
import pytest
import pytest_asyncio
from fastapi import HTTPException

from backend.api.features.library import db as library_db
from backend.api.features.library import triggers
from backend.api.request_path.conftest import Accounts
from backend.api.request_path.removal_waits import Hold, removal_during
from backend.api.request_path.v2_delete_scene import (
    KINDS,
    Kind,
    MakeScene,
    Scene,
    scenes,
)
from backend.data import execution as execution_db

pytestmark = pytest.mark.asyncio(loop_scope="session")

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
    module, name = DELETES[kind]
    hold = Hold()
    monkeypatch.setattr(module, name, hold.before(getattr(module, name)))

    waited, response = await removal_during(
        admin.delete_with_the_key(api), hold, admin.suspend_in_squad, _lock(admin)
    )

    assert (waited, response.status_code, await admin.still_there()) == (
        True,
        204,
        False,
    ), response.text


@pytest.mark.parametrize("fails", [False, True], ids=["deleted", "delete fails"])
@pytest.mark.parametrize("deleted", ["with the key", "in the web app"])
async def test_a_removal_doesnt_wait_for_a_presets_webhook_to_be_deregistered(
    api: httpx.AsyncClient,
    scene: MakeScene,
    monkeypatch: pytest.MonkeyPatch,
    deleted: str,
    fails: bool,
):
    admin = await scene("preset", team_admin=True, webhook=True)
    delete = (
        admin.delete_with_the_key
        if deleted == "with the key"
        else admin.delete_in_the_web_app
    )
    pruned: list[str] = []

    async def prune(_user_id: str, webhook_id: str) -> None:
        pruned.append(webhook_id)

    async def failed_delete(*_args, **_kwargs) -> None:
        raise HTTPException(418, detail="The delete failed")

    # Deregistering calls the webhook's provider: held here, as a slow one is.
    hold = Hold()
    monkeypatch.setattr(triggers, "_prune_dangling_webhook", hold.before(prune))
    if fails:
        # After the webhook is detached, so it still has to be deregistered.
        monkeypatch.setattr(library_db, "delete_preset", failed_delete)

    waited, response = await removal_during(
        delete(api), hold, admin.suspend_in_squad, _lock(admin)
    )

    assert (waited, response.status_code, len(pruned), await admin.still_there()) == (
        False,
        418 if fails else 204,
        1,
        fails,
    ), response.text


def _lock(scene: Scene) -> str:
    """The caller's lock in the organization, one a delete holds."""
    return f"tenancy:org-user:{scene.org_id}:{scene.caller.user_id}"
