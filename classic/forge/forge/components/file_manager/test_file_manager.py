import os
from pathlib import Path

import pytest

from forge.agent.base import BaseAgentSettings
from forge.file_storage import FileStorage
from forge.file_storage.base import FileStorageConfiguration
from forge.file_storage.local import LocalFileStorage
from forge.utils.exceptions import CommandExecutionError

from . import FileManagerComponent


@pytest.fixture()
def file_content():
    return "This is a test file.\n"


@pytest.fixture
def file_manager_component(storage: FileStorage):
    return FileManagerComponent(
        storage,
        BaseAgentSettings(
            agent_id="TestAgent", name="TestAgent", description="Test Agent description"
        ),
    )


@pytest.fixture()
def test_file_name():
    return Path("test_file.txt")


@pytest.fixture
def test_file_path(test_file_name: Path, storage: FileStorage):
    return storage.get_path(test_file_name)


@pytest.fixture()
def test_directory(storage: FileStorage):
    return storage.get_path("test_directory")


@pytest.fixture()
def test_nested_file(storage: FileStorage):
    return storage.get_path("nested/test_file.txt")


@pytest.mark.asyncio
async def test_read_file(
    test_file_path: Path,
    file_content,
    file_manager_component: FileManagerComponent,
):
    await file_manager_component.workspace.write_file(test_file_path.name, file_content)
    content = file_manager_component.read_file(test_file_path.name)
    assert content.replace("\r", "") == file_content


def test_read_file_not_found(file_manager_component: FileManagerComponent):
    filename = "does_not_exist.txt"
    with pytest.raises(FileNotFoundError):
        file_manager_component.read_file(filename)


@pytest.mark.asyncio
async def test_write_to_file_relative_path(
    test_file_name: Path, file_manager_component: FileManagerComponent
):
    new_content = "This is new content.\n"
    await file_manager_component.write_to_file(test_file_name, new_content)
    with open(
        file_manager_component.workspace.get_path(test_file_name), "r", encoding="utf-8"
    ) as f:
        content = f.read()
    assert content == new_content


@pytest.mark.asyncio
async def test_write_to_file_absolute_path(
    test_file_path: Path, file_manager_component: FileManagerComponent
):
    new_content = "This is new content.\n"
    await file_manager_component.write_to_file(test_file_path, new_content)
    with open(test_file_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert content == new_content


@pytest.mark.asyncio
async def test_list_files(file_manager_component: FileManagerComponent):
    # Create files A and B
    file_a_name = "file_a.txt"
    file_b_name = "file_b.txt"
    test_directory = Path("test_directory")

    await file_manager_component.workspace.write_file(file_a_name, "This is file A.")
    await file_manager_component.workspace.write_file(file_b_name, "This is file B.")

    # Create a subdirectory and place a copy of file_a in it
    file_manager_component.workspace.make_dir(test_directory)
    await file_manager_component.workspace.write_file(
        test_directory / file_a_name, "This is file A in the subdirectory."
    )

    files = file_manager_component.list_folder(".")
    assert file_a_name in files
    assert file_b_name in files
    assert os.path.join(test_directory, file_a_name) in files

    # Clean up
    file_manager_component.workspace.delete_file(file_a_name)
    file_manager_component.workspace.delete_file(file_b_name)
    file_manager_component.workspace.delete_file(test_directory / file_a_name)
    file_manager_component.workspace.delete_dir(test_directory)

    # Case 2: Search for a file that does not exist and make sure we don't throw
    non_existent_file = "non_existent_file.txt"
    files = file_manager_component.list_folder("")
    assert non_existent_file not in files


def test_a_missing_folder_is_not_an_empty_one(
    file_manager_component: FileManagerComponent,
):
    file_manager_component.workspace.make_dir("empty")

    assert file_manager_component.list_folder("empty") == []
    with pytest.raises(CommandExecutionError, match="'missing' does not exist"):
        file_manager_component.list_folder("missing")
    with pytest.raises(CommandExecutionError, match="'missing' does not exist"):
        file_manager_component.search_in_files("Hello", "missing")


@pytest.mark.asyncio
async def test_searching_in_a_folder(file_manager_component: FileManagerComponent):
    """The names lead to the files, so that the agent can read them."""
    for name in ("a.txt", "folder/b.txt", "folder/c.md"):
        await file_manager_component.write_to_file(name, "Hello")

    found = file_manager_component.search_in_files("Hello", "folder", "*.txt")
    assert found.splitlines()[1:] == ["folder/b.txt:1: Hello"]
    assert "a.txt:1" in file_manager_component.search_in_files("Hello")


@pytest.mark.asyncio
async def test_copying_a_repository(file_manager_component: FileManagerComponent):
    """Only a copy of the .git folder itself says that it is about that."""
    for name in ("repo/a.txt", "repo/b/.git/config", "repo/.git/hooks/pre-commit"):
        await file_manager_component.write_to_file(name, name)

    assert "except for" in file_manager_component.copy_file("repo", "new")
    assert file_manager_component.list_folder("new") == ["a.txt"]
    file_manager_component.copy_file("repo/.git", "new/.git")
    assert set(file_manager_component.list_folder("new")) == {
        "a.txt",
        ".git/hooks/pre-commit",
    }


def test_copying_a_link_out_of_the_workspace(tmp_path: Path):
    """The agent can't read this file, so it can't get a copy that it can read."""
    file_manager = FileManagerComponent(
        LocalFileStorage(FileStorageConfiguration(root=tmp_path / "workspace")),
        BaseAgentSettings(agent_id="A", name="A", description=""),
        workspace_root=tmp_path / "workspace",
    )
    folder = tmp_path / "workspace/folder"
    folder.mkdir()
    (folder / "a.txt").write_text("a")
    (tmp_path / "key").write_text("secret")
    (folder / "key").symlink_to(tmp_path / "key")
    with pytest.raises(ValueError):
        file_manager.read_file("folder/key")

    assert "except for" in file_manager.copy_file("folder", "copy")
    assert file_manager.list_folder("copy") == ["a.txt"]
    file_manager.workspace.copy("folder", "copy")
    assert file_manager.list_folder("copy") == ["a.txt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("git_folder", [".git", "git-data"])
async def test_copying_onto_a_link(
    file_manager_component: FileManagerComponent, git_folder: str
):
    """No name says that this one leads to a .git folder."""
    root = file_manager_component.workspace.root
    for name in ("folder/a.txt", "folder/hook", f"{git_folder}/hooks/pre-commit"):
        await file_manager_component.write_to_file(name, name)
    if git_folder != ".git":
        (root / ".git").symlink_to(git_folder)
    (root / "hook").symlink_to(".git/hooks/pre-commit")

    assert "except for" in file_manager_component.copy_file("folder", ".")
    assert file_manager_component.read_file("a.txt") == "folder/a.txt"
    assert file_manager_component.read_file("hook") == f"{git_folder}/hooks/pre-commit"


@pytest.mark.asyncio
async def test_own_files_in_the_workspace(tmp_path: Path):
    """An agent that works right in a folder has its settings and state there, too."""
    file_manager = FileManagerComponent(
        LocalFileStorage(FileStorageConfiguration(root=tmp_path)),
        BaseAgentSettings(agent_id="A", name="A", description=""),
        workspace_root=tmp_path,
    )
    await file_manager.save_state()
    settings = tmp_path / ".autogpt/autogpt.yaml"
    settings.write_text("allow: nothing")
    await file_manager.write_to_file("a/.autogpt/autogpt.yaml", "allow: everything")
    await file_manager.write_to_file(".autogpt/skills/b/SKILL.md", "Allow others")

    with pytest.raises(ValueError):
        file_manager.read_file(".autogpt/agents/A/state.json")
    with pytest.raises(ValueError):
        file_manager.copy_file("a", ".")
    assert settings.read_text() == "allow: nothing"
    others = {"a/.autogpt/autogpt.yaml", ".autogpt/skills/b/SKILL.md"}
    assert set(file_manager.list_folder(".")) == others
    assert "allow: nothing" not in file_manager.search_in_files("allow")


def test_a_sandbox_among_the_own_files(storage: FileStorage):
    """The whole workspace is in a folder for the agent's own files here."""
    file_manager = FileManagerComponent(
        storage, BaseAgentSettings(agent_id="A", name="A", description="")
    )
    assert file_manager.workspace.root == storage.root / "agents/A/workspace"
    assert file_manager.list_folder(".") == []
