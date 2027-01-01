"""A chat with several folders sends each path to the folder that holds it."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.tools.local_pc_relay_test_support import FakeWebSocket
from backend.copilot.tools.local_pc_shim import LocalPCShim


def _shim(root: str, name: str, platform: str = "darwin") -> LocalPCShim:
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.sandbox_id = name
    shim.platform = platform
    shim.allowed_root = root
    shim._own_files = MagicMock(name=f"{name}.files")
    for method in ("read", "read_capped", "write", "stat", "list", "delete", "move"):
        setattr(shim._own_files, method, AsyncMock(return_value=name))
    shim._own_commands = MagicMock(name=f"{name}.commands")
    shim._own_commands.run = AsyncMock(return_value=name)
    shim.files = shim._own_files
    shim.commands = shim._own_commands
    return shim


@pytest.fixture
def chat() -> LocalPCShim:
    first = _shim("/work/one", "one")
    first.add_folder_shim("f1", _shim("/work/two", "two"))
    first.add_folder_shim("f2", _shim("/work/one/nested", "nested"))
    return first


@pytest.mark.asyncio
async def test_a_path_goes_to_the_folder_that_holds_it(chat: LocalPCShim):
    assert await chat.files.read("/work/one/a.txt") == "one"
    assert await chat.files.read("/work/two/b.txt") == "two"
    await chat.files.write("/work/two/c.txt", "x")
    chat.folder_shims["f1"]._own_files.write.assert_awaited_once_with(
        "/work/two/c.txt", "x"
    )
    chat._own_files.write.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_deepest_folder_wins_when_folders_nest(chat: LocalPCShim):
    assert await chat.files.read("/work/one/nested/x.py") == "nested"
    assert await chat.files.read("/work/one/other/x.py") == "one"


@pytest.mark.asyncio
async def test_a_sibling_with_a_shared_name_prefix_is_not_inside(chat: LocalPCShim):
    # "/work/twofold" is not under "/work/two".
    assert await chat.files.read("/work/twofold/x") == "one"
    chat._own_files.read.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_path_in_no_folder_goes_to_the_first_folder_to_be_refused(
    chat: LocalPCShim,
):
    """The first folder's jail on the computer refuses it; no other folder's
    grant is tried, so no grant can reach past its own folder."""
    assert await chat.files.read("/etc/passwd") == "one"
    chat.folder_shims["f1"]._own_files.read.assert_not_awaited()
    chat.folder_shims["f2"]._own_files.read.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_move_between_folders_is_refused_and_touches_nothing(
    chat: LocalPCShim,
):
    with pytest.raises(OSError, match="one folder to another"):
        await chat.files.move("/work/one/a", "/work/two/a")

    chat._own_files.move.assert_not_awaited()
    chat.folder_shims["f1"]._own_files.move.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_move_inside_one_folder_goes_through(chat: LocalPCShim):
    await chat.files.move("/work/two/a", "/work/two/b")

    chat.folder_shims["f1"]._own_files.move.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_command_runs_in_the_folder_of_its_working_directory(
    chat: LocalPCShim,
):
    assert await chat.commands.run("ls", cwd="/work/two/src") == "two"
    assert await chat.commands.run("ls") == "one"
    assert await chat.commands.run("ls", cwd="/work/one") == "one"


@pytest.mark.asyncio
async def test_a_single_folder_chat_keeps_its_plain_file_surface():
    shim = _shim("/work/one", "one")

    assert shim.folder_shims == {}
    assert shim.files is shim._own_files
    assert shim.shim_for_path("/anywhere") is shim


def test_windows_paths_are_matched_without_regard_to_case_or_slash_direction():
    first = _shim("C:\\Work\\One", "one", platform="win32")
    first.add_folder_shim("f1", _shim("C:\\Work\\Two", "two", platform="win32"))

    assert first.shim_for_path("c:/work/two/file.txt") is first.folder_shims["f1"]
    assert first.shim_for_path("C:\\Work\\One\\x") is first


def test_posix_roots_that_differ_only_by_case_stay_distinct():
    first = _shim("/work/Repo", "upper")
    first.add_folder_shim("f1", _shim("/work/repo", "lower"))

    assert first.shim_for_path("/work/repo/a.txt") is first.folder_shims["f1"]
    assert first.shim_for_path("/work/Repo/a.txt") is first


@pytest.mark.parametrize("platform", ["darwin", "Darwin", "macOS"])
def test_a_macos_case_alias_reaches_the_only_matching_folder(platform: str):
    first = _shim("/work/one", "one", platform=platform)
    first.add_folder_shim("f1", _shim("/work/Repo", "repo", platform=platform))

    assert first.shim_for_path("/work/repo/a.txt") is first.folder_shims["f1"]
    assert first.shim_for_path("/work/Repo/a.txt") is first.folder_shims["f1"]


def test_a_linux_path_does_not_follow_a_case_alias():
    first = _shim("/work/one", "one", platform="linux")
    first.add_folder_shim("f1", _shim("/work/Repo", "repo", platform="linux"))

    assert first.shim_for_path("/work/repo/a.txt") is first
    assert first.shim_for_path("/work/Repo/a.txt") is first.folder_shims["f1"]


def test_a_backslash_is_part_of_a_posix_file_name():
    first = _shim("/work/one", "one")
    first.add_folder_shim("f1", _shim("/work/one\\two", "two"))

    assert first.shim_for_path("/work/one\\two/a.txt") is first.folder_shims["f1"]
    assert first.shim_for_path("/work/one/two/a.txt") is first


@pytest.mark.asyncio
async def test_ending_the_first_folders_connection_ends_every_folders():
    channels = [FakeWebSocket() for _ in range(3)]
    first, *others = [
        LocalPCShim(f"chat-f{n}", channel) for n, channel in enumerate(channels)
    ]
    for n, other in enumerate(others, 1):
        first.add_folder_shim(f"f{n}", other)

    await asyncio.wait_for(first.kill(), 30)

    assert [channel.closed.is_set() for channel in channels] == [True] * 3
    assert all(shim._recv_task.done() for shim in (first, *others))
    assert first.folder_shims == {}
