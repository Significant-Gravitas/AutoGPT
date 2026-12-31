"""Real-database coverage for library folder names, nesting depth and count.

A live folder name is unique among its siblings, roots included, and a
soft-deleted folder gives its name back. Both rules live in partial unique
indexes, so only a real database can show them working.

Folders nest at most ``MAX_FOLDER_DEPTH`` levels deep, and the tree never comes
back deeper than that, whatever the table holds. A user has at most
``MAX_FOLDERS_PER_USER`` live folders.
"""

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable

import prisma.models
import pytest

from backend.api.features.library import db
from backend.api.features.library import model as library_model
from backend.api.features.library.exceptions import (
    FolderAlreadyExistsError,
    FolderValidationError,
)
from backend.api.features.orgs.db import create_org
from backend.data.db import query_raw_with_schema
from backend.data.tenancy import tenancy_for_new_row
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer
from backend.util.text_limits import MAX_NAME_LENGTH


async def _user() -> str:
    suffix = uuid.uuid4().hex[:8]
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"library-folders-{suffix}@example.com",
            "name": "Folder Owner",
        }
    )
    return user.id


async def _mine(user_id: str) -> dict[str, str | None]:
    """Where a call naming no org puts the user's folders, their personal
    org and its default team, which the calls that read or change those
    folders name, as the web app does."""
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    return {"organization_id": organization_id, "team_id_restriction": team_id}


@pytest.mark.asyncio(loop_scope="session")
async def test_two_root_folders_cannot_share_a_name(server: SpinTestServer):
    user_id = await _user()
    await db.create_folder(user_id, "Work")

    with pytest.raises(FolderAlreadyExistsError):
        await db.create_folder(user_id, "Work")


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "base_name, second_name",
    [
        ("Imports", "Imports (2)"),
        ("x" * MAX_NAME_LENGTH, "x" * (MAX_NAME_LENGTH - 4) + " (2)"),
    ],
    ids=["short", "at-limit"],
)
async def test_unique_name_helper_suffixes_a_root_clash(
    server: SpinTestServer, base_name: str, second_name: str
):
    user_id = await _user()
    first = await db.create_folder_with_unique_name(user_id, base_name)
    second = await db.create_folder_with_unique_name(user_id, base_name)

    assert first.name == base_name
    assert second.name == second_name


@pytest.mark.asyncio(loop_scope="session")
async def test_a_deleted_folder_gives_its_name_back(server: SpinTestServer):
    user_id = await _user()
    parent = await db.create_folder(user_id, "Clients")

    for parent_id in (None, parent.id):
        gone = await db.create_folder(user_id, "Archive", parent_id=parent_id)
        await db.delete_folder(gone.id, user_id, **await _mine(user_id))

        again = await db.create_folder(user_id, "Archive", parent_id=parent_id)
        assert again.id != gone.id


@pytest.mark.asyncio(loop_scope="session")
async def test_renaming_onto_a_deleted_sibling_name_is_allowed(
    server: SpinTestServer,
):
    user_id = await _user()
    mine = await _mine(user_id)
    gone = await db.create_folder(user_id, "Drafts")
    await db.delete_folder(gone.id, user_id, **mine)
    other = await db.create_folder(user_id, "Scratch")

    renamed = await db.update_folder(other.id, user_id, name="Drafts", **mine)
    assert renamed.name == "Drafts"

    live = await db.create_folder(user_id, "Notes")
    with pytest.raises(FolderAlreadyExistsError):
        await db.update_folder(live.id, user_id, name="Drafts", **mine)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_root_name_is_unique_per_workspace_not_per_user(
    server: SpinTestServer,
):
    """Each organization lists only its own folders, so the same user's root
    folder elsewhere must not block the name here."""
    user_id = await _user()
    org_a, org_b = [
        (await create_org(f"Folders {s}", f"folders-{s}", user_id)).id
        for s in (uuid.uuid4().hex[:8], uuid.uuid4().hex[:8])
    ]
    first = await db.create_folder(user_id, "Work", organization_id=org_a)
    second = await db.create_folder(user_id, "Work", organization_id=org_b)
    assert first.id != second.id

    with pytest.raises(FolderAlreadyExistsError):
        await db.create_folder(user_id, "Work", organization_id=org_a)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_user_at_the_folder_cap_cannot_create_another(
    server: SpinTestServer, caplog: pytest.LogCaptureFixture
):
    user_id = await _user()
    organization_id = await _personal_org(user_id)
    await prisma.models.LibraryFolder.prisma().create_many(
        data=[
            {
                "name": f"Folder {i}",
                "userId": user_id,
                "organizationId": organization_id,
            }
            for i in range(db.MAX_FOLDERS_PER_USER)
        ]
    )

    with caplog.at_level(logging.ERROR, logger=db.__name__):
        with pytest.raises(FolderValidationError):
            await db.create_folder(user_id, "One too many")

    hit = _limit_hit(caplog)
    assert (hit.user_id, hit.limit, hit.measured, hit.cap) == (
        user_id,
        "folder_count",
        db.MAX_FOLDERS_PER_USER,
        db.MAX_FOLDERS_PER_USER,
    )

    # A deleted folder gives its place back.
    spare = await prisma.models.LibraryFolder.prisma().find_first(
        where={"userId": user_id}
    )
    assert spare
    await db.delete_folder(spare.id, user_id)
    await db.create_folder(user_id, "Replacement")


@pytest.mark.asyncio(loop_scope="session")
async def test_folders_cannot_be_created_deeper_than_the_cap(
    server: SpinTestServer, caplog: pytest.LogCaptureFixture
):
    user_id = await _user()
    parent_id = None
    for _ in range(db.MAX_FOLDER_DEPTH):
        parent_id = (await db.create_folder(user_id, "Level", parent_id=parent_id)).id

    with caplog.at_level(logging.ERROR, logger=db.__name__):
        with pytest.raises(FolderValidationError):
            await db.create_folder(user_id, "Too deep", parent_id=parent_id)

    hit = _limit_hit(caplog)
    assert (hit.user_id, hit.limit, hit.measured, hit.cap) == (
        user_id,
        "folder_depth",
        db.MAX_FOLDER_DEPTH + 1,
        db.MAX_FOLDER_DEPTH,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_folders_cannot_be_moved_deeper_than_the_cap(
    server: SpinTestServer, caplog: pytest.LogCaptureFixture
):
    user_id = await _user()
    chain: list[str] = []
    for _ in range(db.MAX_FOLDER_DEPTH - 1):
        parent_id = chain[-1] if chain else None
        chain.append((await db.create_folder(user_id, "Level", parent_id=parent_id)).id)
    other = await db.create_folder(user_id, "Other")
    child = await db.create_folder(user_id, "Child", parent_id=other.id)

    # The folder itself would fit under the deepest level, but its child would not.
    with caplog.at_level(logging.ERROR, logger=db.__name__):
        with pytest.raises(FolderValidationError):
            await db.move_folder(
                other.id, user_id, target_parent_id=chain[-1], **await _mine(user_id)
            )

    hit = _limit_hit(caplog)
    assert (hit.user_id, hit.limit, hit.measured, hit.cap) == (
        user_id,
        "folder_depth",
        db.MAX_FOLDER_DEPTH + 1,
        db.MAX_FOLDER_DEPTH,
    )

    moved = await db.move_folder(
        child.id, user_id, target_parent_id=chain[-1], **await _mine(user_id)
    )
    assert moved.parent_id == chain[-1]


# Generous: it only bounds how long a broken lock can hang the test. Passing
# never depends on it running out.
_LOCK_WAIT_BOUND_SECONDS = 30


async def _a_move_waits_on_the_folder_move_lock(user_id: str) -> bool:
    rows = await query_raw_with_schema(
        "SELECT count(*)::int AS waiting FROM pg_locks"
        " WHERE locktype = 'advisory' AND NOT granted AND objsubid = 1"
        " AND ((classid::bigint << 32) | objid::bigint)"
        " = hashtextextended($1, 0)",
        f"library-folder-move:{user_id}",
    )
    return rows[0]["waiting"] > 0


async def _until_a_move_waits_on_the_folder_move_lock(user_id: str) -> None:
    while not await _a_move_waits_on_the_folder_move_lock(user_id):
        await asyncio.sleep(0.05)


def _pause_the_first_cycle_check(
    monkeypatch: pytest.MonkeyPatch, until: Callable[[], Awaitable[None]]
) -> asyncio.Event:
    """Stop the first move right after its cycle check, before it writes,
    until *until* returns. Returns an event set once that move has checked."""
    check = db._is_descendant_of
    first_checked = asyncio.Event()

    async def check_then_pause_the_first(*args, **kwargs) -> bool:
        result = await check(*args, **kwargs)
        if not first_checked.is_set():
            first_checked.set()
            await until()
        return result

    monkeypatch.setattr(db, "_is_descendant_of", check_then_pause_the_first)
    return first_checked


async def _folder_parents(*folder_ids: str) -> dict[str, str | None]:
    return {
        f.id: f.parentId
        for f in await prisma.models.LibraryFolder.prisma().find_many(
            where={"id": {"in": list(folder_ids)}}
        )
    }


async def _cancel_unfinished(*tasks: asyncio.Task | None) -> None:
    """Cancel and await every task that hasn't finished, so none outlives the
    test. A no-op once the test has gathered them all."""
    owned = [task for task in tasks if task is not None]
    for task in owned:
        if not task.done():
            task.cancel()
    await asyncio.gather(*owned, return_exceptions=True)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_opposite_move_waits_on_the_lock_until_the_first_has_written(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    """The first move stops after its cycle check. The opposite move must then
    be seen waiting on the folder-move lock before the first move may write,
    and once it gets the lock it sees the first move and is refused."""
    user_id = await _user()
    mine = await _mine(user_id)
    a = await db.create_folder(user_id, "A")
    b = await db.create_folder(user_id, "B")
    release_first = asyncio.Event()
    first_checked = _pause_the_first_cycle_check(monkeypatch, release_first.wait)

    first = asyncio.create_task(
        db.move_folder(a.id, user_id, target_parent_id=b.id, **mine)
    )
    second: asyncio.Task | None = None
    try:
        async with asyncio.timeout(_LOCK_WAIT_BOUND_SECONDS):
            await first_checked.wait()
        second = asyncio.create_task(
            db.move_folder(b.id, user_id, target_parent_id=a.id, **mine)
        )
        try:
            async with asyncio.timeout(_LOCK_WAIT_BOUND_SECONDS):
                await _until_a_move_waits_on_the_folder_move_lock(user_id)
        except TimeoutError:
            pytest.fail("the opposite move never waited on the folder-move lock")
        assert not second.done()
        release_first.set()
        outcomes = await asyncio.gather(first, second, return_exceptions=True)
    finally:
        release_first.set()
        await _cancel_unfinished(first, second)

    assert isinstance(outcomes[0], library_model.LibraryFolder), outcomes
    assert isinstance(outcomes[1], FolderValidationError), outcomes
    assert await _folder_parents(a.id, b.id) == {a.id: b.id, b.id: None}


@pytest.mark.asyncio(loop_scope="session")
async def test_two_opposite_moves_checked_together_cannot_store_a_loop(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    """Forces the bad order: the first move holds its write until the opposite
    move has run its cycle check too. Without the lock both checks pass and
    A -> B -> A is stored; with it the opposite move can only wait on the lock,
    so the first move goes on once that wait is seen."""
    user_id = await _user()
    mine = await _mine(user_id)
    a = await db.create_folder(user_id, "A")
    b = await db.create_folder(user_id, "B")
    second_checked = asyncio.Event()
    check_calls = 0

    async def until_the_other_checks_or_waits_on_the_lock() -> None:
        async def other_checked() -> None:
            await second_checked.wait()

        waits = [
            asyncio.create_task(other_checked()),
            asyncio.create_task(_until_a_move_waits_on_the_folder_move_lock(user_id)),
        ]
        try:
            done, _ = await asyncio.wait(
                waits,
                timeout=_LOCK_WAIT_BOUND_SECONDS,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            await _cancel_unfinished(*waits)
        if not done:
            pytest.fail("the opposite move neither checked nor waited on the lock")

    pause = _pause_the_first_cycle_check(
        monkeypatch, until_the_other_checks_or_waits_on_the_lock
    )
    paused_check = db._is_descendant_of

    async def count_checks(*args, **kwargs) -> bool:
        nonlocal check_calls
        check_calls += 1
        call = check_calls
        result = await paused_check(*args, **kwargs)
        if call == 2:
            second_checked.set()
        return result

    monkeypatch.setattr(db, "_is_descendant_of", count_checks)

    first = asyncio.create_task(
        db.move_folder(a.id, user_id, target_parent_id=b.id, **mine)
    )
    second: asyncio.Task | None = None
    try:
        async with asyncio.timeout(_LOCK_WAIT_BOUND_SECONDS):
            await pause.wait()
        second = asyncio.create_task(
            db.move_folder(b.id, user_id, target_parent_id=a.id, **mine)
        )
        outcomes = await asyncio.gather(first, second, return_exceptions=True)
    finally:
        await _cancel_unfinished(first, second)

    moved = [o for o in outcomes if isinstance(o, library_model.LibraryFolder)]
    refused = [o for o in outcomes if isinstance(o, FolderValidationError)]
    assert (len(moved), len(refused)) == (1, 1), outcomes
    assert None in (await _folder_parents(a.id, b.id)).values()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_empty_target_is_refused_and_null_still_moves_to_root(
    server: SpinTestServer,
):
    user_id = await _user()
    mine = await _mine(user_id)
    parent = await db.create_folder(user_id, "Parent")
    child = await db.create_folder(user_id, "Child", parent_id=parent.id)

    with pytest.raises(FolderValidationError):
        await db.move_folder(child.id, user_id, target_parent_id="", **mine)
    assert (await db.get_folder(child.id, user_id, **mine)).parent_id == parent.id

    moved = await db.move_folder(child.id, user_id, target_parent_id=None, **mine)
    assert moved.parent_id is None


@pytest.mark.asyncio(loop_scope="session")
async def test_tree_lists_folders_stored_deeper_than_the_cap_at_the_top(
    server: SpinTestServer,
):
    user_id = await _user()
    depth = db.MAX_FOLDER_DEPTH + 3
    await _store_chain(user_id, depth)

    tree = await db.get_folder_tree(user_id, **await _mine(user_id))

    assert len(db.collect_tree_ids(tree)) == depth
    assert len(tree) == 4
    levels, node = 1, tree[0]
    while node.children:
        levels, node = levels + 1, node.children[0]
    assert levels == db.MAX_FOLDER_DEPTH


@pytest.mark.asyncio(loop_scope="session")
async def test_a_folder_stored_deeper_than_the_cap_takes_no_new_child(
    server: SpinTestServer,
):
    user_id = await _user()
    deepest_id = await _store_chain(user_id, db.MAX_FOLDER_DEPTH + 3)

    with pytest.raises(FolderValidationError):
        await db.create_folder(user_id, "Deeper", parent_id=deepest_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_stored_loop_does_not_nest_the_tree_past_the_cap(
    server: SpinTestServer,
):
    """A loop of more than ``MAX_FOLDER_DEPTH`` folders numbers one of them past
    the cap and the next from 1, so attaching that one would hand back the whole
    loop as a chain one level too deep. Concurrent moves can store such a loop."""
    user_id = await _user()
    loop_size = db.MAX_FOLDER_DEPTH + 1
    deepest_id = await _store_chain(user_id, loop_size)
    first = await prisma.models.LibraryFolder.prisma().find_first(
        where={"userId": user_id, "parentId": None}
    )
    assert first
    await prisma.models.LibraryFolder.prisma().update(
        where={"id": first.id}, data={"parentId": deepest_id}
    )

    tree = await db.get_folder_tree(user_id, **await _mine(user_id))

    assert len(db.collect_tree_ids(tree)) == loop_size
    assert _levels(tree) <= db.MAX_FOLDER_DEPTH


@pytest.mark.asyncio(loop_scope="session")
async def test_a_loop_in_the_moved_subtree_does_not_pass_the_depth_check(
    server: SpinTestServer,
):
    """Inside a loop a folder's own depth can exceed its descendants', so taking the
    subtree's height as that difference understates it — for the loop's highest-
    numbered folder, down to a single level. The move is refused on its real size."""
    user_id = await _user()
    loop_size = db.MAX_FOLDER_DEPTH + 1
    deepest_id = await _store_chain(user_id, loop_size)
    first = await prisma.models.LibraryFolder.prisma().find_first(
        where={"userId": user_id, "parentId": None}
    )
    assert first
    await prisma.models.LibraryFolder.prisma().update(
        where={"id": first.id}, data={"parentId": deepest_id}
    )
    target = await db.create_folder(user_id, "Target")

    # The row order decides which of the loop's folders is numbered highest, and
    # that one is the folder whose height the old arithmetic read as 1.
    depths = await db._get_folder_depths(user_id)
    in_loop = {fid: depth for fid, depth in depths.items() if fid != target.id}
    highest_numbered = max(in_loop, key=lambda fid: in_loop[fid])

    with pytest.raises(FolderValidationError):
        await db.move_folder(
            highest_numbered, user_id, target.id, **await _mine(user_id)
        )


def test_folder_depths_survive_long_chains_and_cycles():
    chain: dict[str, str | None] = {str(i): str(i - 1) for i in range(1, 5000)}
    chain["0"] = None
    depths = db._folder_depths(chain)
    assert depths["0"] == 1
    assert depths["4999"] == 5000

    # An orphan counts from the top; a cycle ends the walk instead of spinning.
    assert db._folder_depths({"orphan": "gone"}) == {"orphan": 1}
    assert set(db._folder_depths({"a": "b", "b": "a"})) == {"a", "b"}


def _levels(folders: list[library_model.LibraryFolderTree]) -> int:
    """How deep the deepest branch of ``folders`` nests."""
    return max(
        (1 + _levels(folder.children) for folder in folders),
        default=0,
    )


def _limit_hit(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
    """The single record a cap hit must leave, so one hit is one Sentry event."""
    hits = [r for r in caplog.records if r.getMessage() == db.FOLDER_LIMIT_HIT]
    assert len(hits) == 1, f"expected one limit-hit record, got {len(hits)}"
    return hits[0]


async def _store_chain(user_id: str, depth: int) -> str:
    """Nest ``depth`` folders straight in the table, as rows from before the
    cap, where the user's folders are (`_mine`)."""
    mine = await _mine(user_id)
    parent_id: str | None = None
    for level in range(depth):
        row = await prisma.models.LibraryFolder.prisma().create(
            data={
                "name": f"Level {level}",
                "userId": user_id,
                "parentId": parent_id,
                "organizationId": mine["organization_id"],
                "teamId": mine["team_id_restriction"],
            }
        )
        parent_id = row.id
    assert parent_id
    return parent_id


async def _personal_org(user_id: str) -> str:
    """The org a folder the user makes without naming one is stored in."""
    organization_id, _ = await tenancy_for_new_row(user_id, None)
    return organization_id
