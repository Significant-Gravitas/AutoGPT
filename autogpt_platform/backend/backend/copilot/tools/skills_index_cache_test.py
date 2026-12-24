"""The skill index a turn reads is cached for minutes, so every write that
changes an owner's skills has to reach the next read, including a write that
lands while a rebuild is still reading the folder."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from backend.api.external.v2 import files
from backend.api.external.v2.files_test import _auth
from backend.api.features.workspace import routes
from backend.copilot.tools import skills
from backend.copilot.tools.skills import (
    SKILLS_INDEX_CACHE_TTL_S,
    ParsedSkill,
    _claim_skills_cache,
    _read_skills_cache,
    _skills_cache_key,
    _write_skills_cache,
    delete_user_skill,
    invalidate_skills_index_cache,
    invalidate_skills_index_for_path,
    list_user_skills,
    render_skill_markdown,
    store_user_skill,
)
from backend.copilot.tools.skills_test import (
    _cached_skills,
    _FakeRedis,
    _FakeWorkspaceManager,
)
from backend.copilot.tools.skills_test import (
    registry_scope_boundary as registry_scope_boundary,
)
from backend.data import redis_client
from backend.data.redis_client import get_redis_async
from backend.util.testing import is_tcp_port_reachable

USER = "user-1"

requires_redis = pytest.mark.skipif(
    not is_tcp_port_reachable(redis_client.HOST, redis_client.PORT),
    reason="no local Redis reachable; the write-if-claimed script needs one",
)


def _skill(name: str) -> bytes:
    return render_skill_markdown(
        ParsedSkill(name=name, description=f"{name} description", body="steps")
    ).encode()


async def _names(expert_id: str | None = None) -> list[str]:
    return [s.name for s in await list_user_skills(USER, expert_id)]


@pytest.mark.asyncio
@pytest.mark.parametrize("expert_id", [None, "expert-1"])
async def test_a_cached_index_shows_a_store_and_a_delete_on_the_next_read(
    expert_id,
):
    with _cached_skills(_FakeWorkspaceManager()) as redis:
        assert await _names(expert_id) == []
        # Cached for the whole TTL, so a write that left it in place would
        # go unseen by every read below.
        key = _skills_cache_key(USER, expert_id)
        assert redis.ttls[key] == 15 * 60

        await store_user_skill(
            USER, name="fresh", description="d", body="b", expert_id=expert_id
        )
        assert await _names(expert_id) == ["fresh"]

        await delete_user_skill(USER, "fresh", expert_id=expert_id)
        assert await _names(expert_id) == []


@pytest.mark.asyncio
async def test_a_skill_stored_while_the_index_is_rebuilt_shows_on_the_next_read():
    """The rebuild was reading the folder when the skill landed. Caching what
    it read would hide the skill for the whole TTL."""
    fake = _FakeWorkspaceManager()
    fake.files["/skills/old/SKILL.md"] = _skill("old")
    listed, resume = asyncio.Event(), asyncio.Event()
    read_folder = skills._list_user_skills_from_workspace

    async def read_then_wait(*args, **kwargs):
        found = await read_folder(*args, **kwargs)
        listed.set()
        await asyncio.wait_for(resume.wait(), timeout=30)
        return found

    with _cached_skills(fake):
        rebuild = None
        try:
            with patch.object(
                skills, "_list_user_skills_from_workspace", read_then_wait
            ):
                rebuild = asyncio.create_task(list_user_skills(USER))
                await asyncio.wait_for(listed.wait(), timeout=30)
            await store_user_skill(USER, name="new", description="d", body="b")
            resume.set()

            result = await asyncio.wait_for(rebuild, timeout=30)
            assert [s.name for s in result] == ["old"]
            assert await _names() == ["new", "old"]
        finally:
            resume.set()
            if rebuild is not None:
                if not rebuild.done():
                    rebuild.cancel()
                await asyncio.wait_for(
                    asyncio.gather(rebuild, return_exceptions=True), timeout=30
                )


@pytest.mark.asyncio
async def test_a_rejected_assigned_copy_still_allows_a_warm_index():
    fake = _FakeWorkspaceManager()
    fake.files["/skills/missing/SKILL.md"] = _skill("missing")
    for number in range(skills.MAX_SKILLS_PER_EXPERT):
        name = f"kept_{number}"
        fake.files[f"/experts/expert-1/skills/{name}/SKILL.md"] = _skill(name)
    with _cached_skills(fake):
        skills.experts_db().get_expert.return_value.skills = ["missing"]
        with patch.object(
            skills, "copy_skill_to_expert", wraps=skills.copy_skill_to_expert
        ) as copy:
            first = await _names("expert-1")
            assert len(first) == skills.MAX_SKILLS_PER_EXPERT
            assert "missing" not in first
            assert await _names("expert-1") == first
            copy.assert_awaited_once_with(
                USER, "expert-1", "missing", organization_id=None
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("expert_id", [None, "expert-1"])
@pytest.mark.parametrize(
    "error", [None, RuntimeError("cleanup"), asyncio.CancelledError()]
)
async def test_external_file_delete_reaches_the_cached_index(expert_id, error):
    fake = _FakeWorkspaceManager()
    path = f"{skills.skill_folder(expert_id)}/brief/SKILL.md"
    fake.files[path] = _skill("brief")

    async def delete(_file_id):
        del fake.files[path]
        if error is not None:
            raise error
        return True

    manager = SimpleNamespace(
        get_file_info=AsyncMock(return_value=SimpleNamespace(path=path)),
        delete_file=delete,
    )
    with (
        _cached_skills(fake),
        patch.object(
            files, "get_workspace", AsyncMock(return_value=SimpleNamespace(id="ws"))
        ),
        patch.object(files, "WorkspaceManager", return_value=manager),
    ):
        assert await _names(expert_id) == ["brief"]
        if error is None:
            await files.delete_file("file-1", auth=_auth())
        else:
            with pytest.raises(type(error)):
                await files.delete_file("file-1", auth=_auth())
        assert await _names(expert_id) == []


@asynccontextmanager
async def _let_through(*_args, **_kwargs) -> AsyncIterator[None]:
    """The barrier the rename's write takes (`checked_writes`), letting it
    through."""
    yield


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [RuntimeError("lost acknowledgement"), asyncio.CancelledError()]
)
async def test_a_committed_rename_invalidates_after_failure(error):
    fake = _FakeWorkspaceManager()
    path = "/skills/brief/SKILL.md"
    fake.files[path] = _skill("brief")

    async def rename(*_args, **_kwargs):
        fake.files["/skills/brief/notes.md"] = fake.files.pop(path)
        raise error

    ctx = SimpleNamespace(user_id=USER, org_id="org-1", team_id="team-1")
    manager = SimpleNamespace(
        get_file_info=AsyncMock(return_value=SimpleNamespace(path=path))
    )
    with (
        _cached_skills(fake),
        patch.object(
            skills,
            "skill_learning_db",
            return_value=SimpleNamespace(
                resolve_skill_registry_scope=AsyncMock(
                    return_value=SimpleNamespace(
                        organization_id="org-1", team_id="team-1"
                    )
                )
            ),
        ),
        patch.object(
            routes, "get_workspace", AsyncMock(return_value=SimpleNamespace(id="ws"))
        ),
        patch.object(routes, "_manager", return_value=manager),
        patch.object(
            routes,
            "credit_db",
            return_value=SimpleNamespace(
                has_live_resource_access=AsyncMock(return_value=True)
            ),
        ),
        patch.object(routes, "checked_writes", _let_through),
        patch.object(routes, "rename_workspace_file", rename),
    ):
        assert await _names() == ["brief"]
        with pytest.raises(type(error)):
            await routes.rename_workspace_file_route(
                ctx, "file-1", routes.RenameFileRequest(name="notes.md")
            )
        assert await _names() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "owner"),
    [
        ("/skills/brief/SKILL.md", None),
        ("/skills/brief/references/tone.md", None),
        ("/experts/expert-1/skills/brief/SKILL.md", "expert-1"),
        ("/experts/expert-1/skills/brief/scripts/run.py", "expert-1"),
    ],
)
async def test_a_file_changed_in_a_skill_folder_drops_that_owners_index(path, owner):
    owners = [None, "expert-1", "expert-2"]
    redis = _FakeRedis()
    for each in owners:
        redis.store[_skills_cache_key(USER, each)] = "[]"
    with patch(
        "backend.copilot.tools.skills.get_redis_async",
        new=AsyncMock(return_value=redis),
    ):
        await invalidate_skills_index_for_path(USER, path)

    dropped = [o for o in owners if _skills_cache_key(USER, o) not in redis.store]
    assert dropped == [owner]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "/notes.md",
        "/sessions/session-1/skills/brief/SKILL.md",
        "/experts/expert-1/notes.md",
        "/skillset/brief.md",
    ],
)
async def test_a_file_outside_every_skill_folder_drops_no_index(path):
    redis = _FakeRedis()
    keys = [_skills_cache_key(USER, owner) for owner in (None, "expert-1")]
    for key in keys:
        redis.store[key] = "[]"
    with patch(
        "backend.copilot.tools.skills.get_redis_async",
        new=AsyncMock(return_value=redis),
    ):
        await invalidate_skills_index_for_path(USER, path)

    assert sorted(redis.store) == sorted(keys)


@pytest.mark.asyncio
@pytest.mark.parametrize("held", ["finished index", "other claim"])
async def test_a_rebuild_takes_no_claim_over_an_entry_another_holds(held):
    """Two turns can miss at once. The one that claims second must leave the
    index the first just finished, or the first's claim, where it is."""
    redis = _FakeRedis()
    key = _skills_cache_key(USER)
    redis.store[key] = (
        "[]" if held == "finished index" else f"{skills._REBUILDING_MARKER}first"
    )
    before = redis.store[key]
    with patch(
        "backend.copilot.tools.skills.get_redis_async",
        new=AsyncMock(return_value=redis),
    ):
        refused = await _claim_skills_cache(USER)
        after_refusal = redis.store[key]
        del redis.store[key]
        taken = await _claim_skills_cache(USER)

    assert refused is None and after_refusal == before
    assert taken is not None and redis.store[key] == taken


@pytest.mark.asyncio
async def test_a_rebuild_that_fails_frees_the_entry_for_the_next_turn():
    redis = _FakeRedis()
    with (
        patch(
            "backend.copilot.tools.skills.get_redis_async",
            new=AsyncMock(return_value=redis),
        ),
        patch(
            "backend.copilot.tools.skills._list_user_skills_from_workspace",
            new=AsyncMock(side_effect=RuntimeError("storage went away")),
        ),
        pytest.raises(RuntimeError),
    ):
        await list_user_skills(USER)

    assert _skills_cache_key(USER) not in redis.store


@pytest.mark.asyncio
async def test_a_failed_rebuild_leaves_another_rebuilds_claim():
    """A write dropped this rebuild's claim and another rebuild claimed the
    entry since: the failure must not free the other one's claim."""
    redis = _FakeRedis()
    key = _skills_cache_key(USER)
    other = f"{skills._REBUILDING_MARKER}other"

    async def _read_then_fail(*_args, **_kwargs):
        redis.store[key] = other
        raise RuntimeError("storage went away")

    with (
        patch(
            "backend.copilot.tools.skills.get_redis_async",
            new=AsyncMock(return_value=redis),
        ),
        patch(
            "backend.copilot.tools.skills._list_user_skills_from_workspace",
            new=AsyncMock(side_effect=_read_then_fail),
        ),
        pytest.raises(RuntimeError),
    ):
        await list_user_skills(USER)

    assert redis.store[key] == other


@requires_redis
@pytest.mark.asyncio
async def test_on_redis_an_index_is_written_only_while_its_claim_holds():
    """The fake stands in for the write-if-claimed script everywhere else;
    this runs the script itself."""
    user = f"skills-index-{uuid.uuid4().hex}"
    key = _skills_cache_key(user)
    redis = await get_redis_async()
    try:
        claim = await _claim_skills_cache(user)
        assert claim is not None
        # Another turn reading meanwhile rebuilds rather than taking the claim
        # for an index.
        assert await _read_skills_cache(user) is None
        await _write_skills_cache(
            user, [ParsedSkill(name="kept", description="d", body="")], claim=claim
        )
        cached = await _read_skills_cache(user)
        assert cached is not None and [s.name for s in cached] == ["kept"]
        assert 60 < await redis.ttl(key) <= SKILLS_INDEX_CACHE_TTL_S

        # A rebuild that missed before this index landed takes no claim over it.
        assert await _claim_skills_cache(user) is None
        cached = await _read_skills_cache(user)
        assert cached is not None and [s.name for s in cached] == ["kept"]

        await redis.delete(key)
        lost = await _claim_skills_cache(user)
        assert lost is not None
        await invalidate_skills_index_cache(user)
        await _write_skills_cache(
            user, [ParsedSkill(name="stale", description="d", body="")], claim=lost
        )
        assert await redis.get(key) is None

        # A failed rebuild frees its own claim and nobody else's.
        mine = await _claim_skills_cache(user)
        assert mine is not None
        await skills._release_skills_cache_claim(user, None, mine)
        assert await redis.get(key) is None
        theirs = await _claim_skills_cache(user)
        await skills._release_skills_cache_claim(user, None, mine)
        assert await redis.get(key) == theirs
    finally:
        await redis.delete(key)
