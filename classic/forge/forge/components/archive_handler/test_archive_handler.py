import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

from forge.file_storage.base import FileStorage, FileStorageConfiguration
from forge.file_storage.local import LocalFileStorage
from forge.utils.exceptions import CommandExecutionError

from . import ArchiveHandlerComponent


@pytest.fixture
def workspace(storage: FileStorage) -> Path:
    (storage.root / "secret").mkdir()
    (storage.root / "secret/a.txt").write_text("secret")
    (storage.root / "dir/empty").mkdir(parents=True)
    (storage.root / "dir/b.txt").write_text("b")
    storage.protected = lambda path: path.is_relative_to(storage.root / "secret")
    return storage.root


@pytest.fixture
def archive_handler(storage: FileStorage) -> ArchiveHandlerComponent:
    return ArchiveHandlerComponent(storage)


def add(tar: tarfile.TarFile, name: str, type: bytes = tarfile.REGTYPE, link: str = ""):
    member = tarfile.TarInfo(name)
    member.type, member.linkname = type, link
    content = b"" if link else b"changed"
    member.size = len(content)
    tar.addfile(member, io.BytesIO(content))


@pytest.mark.parametrize("suffix", ["zip", "tar", "tar.gz", "tar.bz2"])
def test_there_and_back(
    archive_handler: ArchiveHandlerComponent, workspace: Path, suffix: str
):
    name = f"all.{suffix}"
    archive_handler.create_archive(name, ["dir/b.txt"])
    # Neither the protected files nor the archive itself get into this one
    archive_handler.create_archive(name, ["."])
    contents = json.loads(archive_handler.list_archive(name))["contents"]
    assert {c["name"] for c in contents if not c["is_dir"]} == {"dir/b.txt"}

    archive_handler.extract_archive(name, "out")
    archive_handler.extract_archive(name, "one", members=["dir/b.txt"])
    for folder in ("out", "one"):
        assert (workspace / folder / "dir/b.txt").read_text() == "b"


@pytest.mark.parametrize(
    "name",
    [
        "secret/a.txt",
        "../a.txt",
        ".git/config",
        "x/.GIT/hooks/a",
        # zipfile leaves out the dots, so it would write .git/hooks/a and secret/a.txt
        ".git/../hooks/a",
        "secret/../a.txt",
    ],
)
@pytest.mark.parametrize("suffix", ["zip", "tar"])
def test_extracting_what_must_not_change(
    archive_handler: ArchiveHandlerComponent, workspace: Path, name: str, suffix: str
):
    file = workspace / f"bad.{suffix}"
    if suffix == "zip":
        with zipfile.ZipFile(file, "w") as archive:
            archive.writestr(name, "changed")
    else:
        with tarfile.open(file, "w") as archive:
            add(archive, name)
    before = set(workspace.parent.rglob("*"))
    with pytest.raises(CommandExecutionError, match="Unsafe archive"):
        archive_handler.extract_archive(file.name)
    assert (workspace / "secret/a.txt").read_text() == "secret"
    assert set(workspace.parent.rglob("*")) == before


@pytest.mark.parametrize("type", [tarfile.SYMTYPE, tarfile.LNKTYPE])
@pytest.mark.parametrize("target", ["secret/a.txt", ".git/config", "../a.txt"])
def test_extracting_links(
    archive_handler: ArchiveHandlerComponent, workspace: Path, type: bytes, target: str
):
    """What follows could write through the link."""
    (workspace / ".git").mkdir()
    (workspace / ".git/config").write_text("secret")
    (workspace.parent / "a.txt").write_text("secret")
    with tarfile.open(workspace / "bad.tar", "w") as archive:
        add(archive, "link", type, target)
        add(archive, "link")
    with pytest.raises(CommandExecutionError, match="Unsafe archive"):
        archive_handler.extract_archive("bad.tar")
    assert (workspace / target).read_text() == "secret"


def test_extracting_through_a_link(
    archive_handler: ArchiveHandlerComponent, workspace: Path
):
    """Before the link is there, the path of the file leads to a harmless place."""
    with tarfile.open(workspace / "bad.tar", "w") as archive:
        add(archive, "link", tarfile.SYMTYPE, ".")
        add(archive, "link/secret/a.txt")
    with pytest.raises(CommandExecutionError, match="Unsafe archive"):
        archive_handler.extract_archive("bad.tar")
    assert (workspace / "link").is_symlink()
    assert (workspace / "secret/a.txt").read_text() == "secret"


@pytest.mark.parametrize("name", [".git", "secret"])
def test_extracting_into_a_linked_folder(
    archive_handler: ArchiveHandlerComponent, workspace: Path, name: str
):
    """The link leads to a folder with another name, but the archive names this one."""
    (workspace / "out/real").mkdir(parents=True)
    (workspace / "out/real/b.txt").write_text("b")
    (workspace / "out" / name).symlink_to("real")
    protected = workspace / "out/secret"
    archive_handler.workspace.protected = lambda path: path.is_relative_to(protected)
    with zipfile.ZipFile(workspace / "bad.zip", "w") as archive:
        archive.writestr(f"{name}/b.txt", "changed")
    with pytest.raises(CommandExecutionError, match="Unsafe archive"):
        archive_handler.extract_archive("bad.zip", "out")
    assert (workspace / "out/real/b.txt").read_text() == "b"


def test_extracting_harmless_links(
    archive_handler: ArchiveHandlerComponent, workspace: Path
):
    with tarfile.open(workspace / "good.tar", "w") as archive:
        add(archive, "tools/run", tarfile.SYMTYPE, "../run.sh")
        add(archive, "run.sh")
    archive_handler.extract_archive("good.tar", "out")
    assert (workspace / "out/tools/run").read_text() == "changed"


@pytest.mark.parametrize("suffix", ["zip", "tar"])
def test_a_link_out_of_the_workspace(tmp_path: Path, suffix: str):
    """The archive must not have what the agent can't read."""
    root = tmp_path / "workspace"
    archive_handler = ArchiveHandlerComponent(
        LocalFileStorage(FileStorageConfiguration(root=root))
    )
    (tmp_path / "key").write_text("the content")
    (root / "key").symlink_to(tmp_path / "key")
    (root / "a.txt").write_text("a")
    archive_handler.create_archive(f"all.{suffix}", ["."])
    assert b"the content" not in (root / f"all.{suffix}").read_bytes()
    if suffix == "zip":
        with zipfile.ZipFile(root / "all.zip") as archive:
            assert archive.namelist() == ["a.txt"]
