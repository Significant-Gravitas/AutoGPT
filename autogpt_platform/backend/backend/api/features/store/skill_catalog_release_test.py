"""The catalog loader: a checkout is trusted only when every byte the
manifest names hashes to what it says, and a package is accepted only when
an install would accept it."""

import json
import re
import subprocess
from pathlib import Path

import pytest

from backend.api.features.store import skill_catalog_release
from backend.api.features.store.skill_catalog_checkout import (
    catalog_checkout,
    catalog_overridden,
)
from backend.api.features.store.skill_catalog_fixture import (
    drop_hashes,
    expert_yaml,
    skill_md,
    write_catalog,
)
from backend.api.features.store.skill_catalog_release import (
    BUNDLED_CATALOG,
    BUNDLED_REPOSITORY,
    CatalogError,
    bundled_catalog,
    load_release,
    resolve_catalog,
)
from backend.data.skill_package import package_tree_sha256

_OVERRIDES = ("SKILLS_CATALOG_PATH", "SKILLS_CATALOG_REPO", "SKILLS_CATALOG_REF")


@pytest.fixture
def nothing_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _OVERRIDES:
        monkeypatch.delenv(name, raising=False)


def test_with_nothing_configured_the_bundled_catalog_is_published(
    nothing_configured: None, tmp_path: Path
):
    source = resolve_catalog(tmp_path)

    assert source.root == BUNDLED_CATALOG
    assert source.repository == BUNDLED_REPOSITORY
    # The commit checked out or built from (SENTRY_RELEASE may abbreviate
    # it), or the marker where nothing can name one.
    assert re.fullmatch(r"[0-9a-f]{7,40}|bundled", source.revision)
    release = load_release(source.root)
    assert release.packages and release.experts


def test_readers_outside_a_deploy_get_the_bundled_catalog_without_a_download(
    nothing_configured: None,
):
    assert catalog_checkout() == bundled_catalog()
    assert not catalog_overridden()


@pytest.mark.parametrize("name", _OVERRIDES)
def test_any_catalog_setting_counts_as_another_catalog(
    nothing_configured: None, monkeypatch: pytest.MonkeyPatch, name: str
):
    monkeypatch.setenv(name, "x")

    assert catalog_overridden()


def test_a_ref_without_a_repo_is_refused(
    nothing_configured: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv("SKILLS_CATALOG_REF", "v1")

    with pytest.raises(CatalogError, match="names no repo"):
        resolve_catalog(tmp_path)
    with pytest.raises(CatalogError, match="names no repo"):
        catalog_checkout()


@pytest.mark.parametrize(
    ("built_from", "revision"),
    [
        pytest.param("0e920426f561e1835ec29065a341bdd3e47b423d", None, id="full-sha"),
        pytest.param("0e920426f5", None, id="short-sha"),
        pytest.param("", "bundled", id="unnamed"),
        pytest.param("v0.12.2", "bundled", id="not-a-commit"),
    ],
)
def test_an_image_names_the_commit_it_was_built_from(
    monkeypatch: pytest.MonkeyPatch, built_from: str, revision: str | None
):
    """An image has no git checkout to ask; its build sets SENTRY_RELEASE."""
    monkeypatch.setattr(skill_catalog_release, "_git_head", lambda path: None)
    monkeypatch.setenv("SENTRY_RELEASE", built_from)

    assert bundled_catalog().revision == (revision or built_from)


def test_the_bundled_catalog_loads():
    assert load_release(BUNDLED_CATALOG).packages


def _committed_catalog(root: Path, repo: Path | None = None) -> Path:
    write_catalog(root, {"demo": {}})
    (root / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    for command in (
        ["init", "--quiet"],
        ["add", "."],
        [*identity, "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "catalog"],
    ):
        subprocess.run(
            ["git", *command],
            cwd=repo or root,
            env=skill_catalog_release._git_env(),
            check=True,
        )
    return root


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param("catalog.yml", id="edited"),
        pytest.param("skills/demo/notes.md", id="untracked"),
        pytest.param("skills/demo/__pycache__/run.pyc", id="ignored"),
    ],
)
def test_a_local_publish_refuses_uncommitted_changes(
    nothing_configured: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    changed: str,
):
    root = _committed_catalog(tmp_path)
    monkeypatch.setenv("SKILLS_CATALOG_PATH", str(root))
    path = root / changed
    path.parent.mkdir(exist_ok=True)
    path.write_text("changed\n", encoding="utf-8")

    with pytest.raises(CatalogError, match="commit or remove"):
        resolve_catalog(tmp_path)
    assert catalog_checkout().root == root


def test_a_local_publish_of_a_clean_checkout_names_its_commit(
    nothing_configured: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    root = _committed_catalog(tmp_path)
    monkeypatch.setenv("SKILLS_CATALOG_PATH", str(root))
    (root / "tools/__pycache__").mkdir(parents=True)
    (root / "tools/__pycache__/check.pyc").write_bytes(b"")

    assert re.fullmatch(r"[0-9a-f]{40}", resolve_catalog(tmp_path).revision)


def test_a_local_publish_of_a_folder_outside_git_is_marked_local(
    nothing_configured: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setenv(
        "SKILLS_CATALOG_PATH", str(write_catalog(tmp_path, {"demo": {}}))
    )

    assert resolve_catalog(tmp_path).revision == "local"


def test_a_local_publish_ignores_changes_outside_the_catalog(
    nothing_configured: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    root = _committed_catalog(tmp_path / "catalog", repo=tmp_path)
    (tmp_path / "elsewhere.md").write_text("changed\n", encoding="utf-8")
    monkeypatch.setenv("SKILLS_CATALOG_PATH", str(root))

    assert re.fullmatch(r"[0-9a-f]{40}", resolve_catalog(tmp_path).revision)


def test_a_local_publish_refuses_a_checkout_git_cannot_read(
    nothing_configured: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    root = _committed_catalog(tmp_path)
    monkeypatch.setattr(skill_catalog_release, "_git_head", lambda path: None)
    monkeypatch.setenv("SKILLS_CATALOG_PATH", str(root))

    with pytest.raises(CatalogError, match="git could not read"):
        resolve_catalog(tmp_path)


def test_a_local_publish_checks_its_own_checkout_when_git_points_elsewhere(
    nothing_configured: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    clean = _committed_catalog(tmp_path / "clean")
    dirty = _committed_catalog(tmp_path / "dirty")
    (dirty / "catalog.yml").write_text("changed\n", encoding="utf-8")
    monkeypatch.setenv("GIT_DIR", str(clean / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(clean))
    monkeypatch.setenv("SKILLS_CATALOG_PATH", str(dirty))

    with pytest.raises(CatalogError, match="commit or remove"):
        resolve_catalog(tmp_path)


def test_a_release_loads_its_packages_experts_and_retirements(tmp_path: Path):
    write_catalog(
        tmp_path,
        {
            "cold-email": {"references/a.md": "# a\n", "scripts/run.py": "print(1)\n"},
            "warm-intro": {},
        },
        experts={"max": expert_yaml("max", ["cold-email", "warm-intro"])},
        retirements=["old-skill"],
        retired_experts=["blake"],
        executable={"cold-email/scripts/run.py"},
    )

    release = load_release(tmp_path)

    assert release.release_key == "test-release"
    assert [p.slug for p in release.packages] == ["cold-email", "warm-intro"]
    cold = release.packages[0]
    assert cold.skill_markdown == skill_md("cold-email")
    assert [(f.relative_path, f.is_executable) for f in cold.files] == [
        ("references/a.md", False),
        ("scripts/run.py", True),
    ]
    assert cold.parsed.description == "cold-email description"
    assert release.retirements == ["old-skill"]
    assert release.retired_experts == ["blake"]
    assert [e["key"] for e in release.experts] == ["max"]
    assert release.experts[0]["bundled_skills"] == ["cold-email", "warm-intro"]


def test_package_hash_is_the_catalogs_tree_hash(tmp_path: Path):
    write_catalog(tmp_path, {"demo": {"references/x.md": "x\n"}})
    manifest = json.loads((tmp_path / "release.json").read_text(encoding="utf-8"))

    release = load_release(tmp_path)

    assert release.packages[0].package_sha256 == manifest["packages"][0]["tree_sha256"]
    files = [
        (f["path"], f["sha256"], f["executable"])
        for f in manifest["packages"][0]["files"]
    ]
    assert release.packages[0].package_sha256 == package_tree_sha256(files)


def test_an_edited_file_fails_the_hash_check(tmp_path: Path):
    write_catalog(tmp_path, {"demo": {"references/x.md": "x\n"}})
    (tmp_path / "skills/demo/references/x.md").write_text("edited\n", encoding="utf-8")

    with pytest.raises(CatalogError, match="does not match its hash"):
        load_release(tmp_path)


def test_an_unlisted_file_fails(tmp_path: Path):
    write_catalog(tmp_path, {"demo": {}})
    (tmp_path / "skills/demo/extra.md").write_text("stray\n", encoding="utf-8")

    with pytest.raises(CatalogError, match="unlisted"):
        load_release(tmp_path)


def test_a_manifest_that_disagrees_with_the_catalog_fails(tmp_path: Path):
    write_catalog(tmp_path, {"demo": {}})
    manifest = json.loads((tmp_path / "release.json").read_text(encoding="utf-8"))
    manifest["packages"][0]["slug"] = "other"
    (tmp_path / "release.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(CatalogError, match="disagree"):
        load_release(tmp_path)


def test_without_hashes_the_list_decides_what_is_executable(tmp_path: Path):
    write_catalog(
        tmp_path,
        {"demo": {"listed.py": "print(1)\n", "unlisted.py": "print(2)\n"}},
        executable={"demo/listed.py"},
    )
    (tmp_path / "skills/demo/listed.py").chmod(0o644)
    (tmp_path / "skills/demo/unlisted.py").chmod(0o755)

    release = load_release(drop_hashes(tmp_path))

    assert [(f.relative_path, f.is_executable) for f in release.packages[0].files] == [
        ("listed.py", True),
        ("unlisted.py", False),
    ]


@pytest.mark.parametrize(
    ("executable_files", "message"),
    [(None, "'executable_files' is missing"), (["demo/gone.py"], "demo/gone.py")],
)
def test_without_hashes_a_wrong_executable_list_fails(
    tmp_path: Path, executable_files: list[str] | None, message: str
):
    drop_hashes(write_catalog(tmp_path, {"demo": {}}))
    manifest = json.loads((tmp_path / "release.json").read_text(encoding="utf-8"))
    del manifest["executable_files"]
    if executable_files is not None:
        manifest["executable_files"] = executable_files
    (tmp_path / "release.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(CatalogError, match=message):
        load_release(tmp_path)


def test_without_hashes_a_catalog_with_no_experts_folder_loads(tmp_path: Path):
    drop_hashes(write_catalog(tmp_path, {"demo": {}}))
    (tmp_path / "experts").rmdir()

    assert load_release(tmp_path).experts == []


def test_without_hashes_the_manifest_fingerprint_covers_the_files(tmp_path: Path):
    drop_hashes(write_catalog(tmp_path, {"demo": {"run.py": "print(1)\n"}}))
    before = load_release(tmp_path).manifest_sha256
    (tmp_path / "skills/demo/run.py").write_text("print(2)\n", encoding="utf-8")

    assert load_release(tmp_path).manifest_sha256 != before


def test_without_hashes_a_linked_package_folder_fails_unread(tmp_path: Path):
    root = tmp_path / "catalog"
    root.mkdir()
    drop_hashes(write_catalog(root, {"demo": {}}))
    outside = tmp_path / "outside"
    (root / "skills/demo").rename(outside)
    (outside / "inner").symlink_to(outside / "SKILL.md")
    (root / "skills/demo").symlink_to(outside, target_is_directory=True)

    with pytest.raises(CatalogError, match="skills/demo/ is missing"):
        load_release(root)


def test_without_hashes_a_linked_skills_folder_fails(tmp_path: Path):
    root = tmp_path / "catalog"
    root.mkdir()
    drop_hashes(write_catalog(root, {"demo": {}}))
    outside = tmp_path / "skills"
    (root / "skills").rename(outside)
    (root / "skills").symlink_to(outside, target_is_directory=True)

    with pytest.raises(CatalogError, match="skills/ is missing"):
        load_release(root)


def test_without_hashes_a_linked_expert_file_fails_unread(tmp_path: Path):
    root = tmp_path / "catalog"
    root.mkdir()
    write_catalog(root, {"demo": {}}, experts={"max": expert_yaml("max", ["demo"])})
    drop_hashes(root)
    outside = tmp_path / "max.yml"
    outside.write_text("key: [unclosed\n", encoding="utf-8")
    (root / "experts/max.yml").unlink()
    (root / "experts/max.yml").symlink_to(outside)

    with pytest.raises(CatalogError, match="experts/max.yml is missing"):
        load_release(root)


def test_without_hashes_a_linked_experts_folder_fails_unread(tmp_path: Path):
    root = tmp_path / "catalog"
    root.mkdir()
    drop_hashes(write_catalog(root, {"demo": {}}))
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "stray.yml").write_text("key: [unclosed\n", encoding="utf-8")
    (root / "experts").rmdir()
    (root / "experts").symlink_to(outside, target_is_directory=True)

    with pytest.raises(CatalogError, match="experts/ is missing"):
        load_release(root)


def test_an_unknown_schema_is_refused(tmp_path: Path):
    write_catalog(tmp_path, {"demo": {}})
    manifest = json.loads((tmp_path / "release.json").read_text(encoding="utf-8"))
    manifest["schema_version"] = 1
    (tmp_path / "release.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(CatalogError, match="schema_version"):
        load_release(tmp_path)


def test_a_skill_whose_name_differs_from_its_slug_fails(tmp_path: Path):
    write_catalog(tmp_path, {"demo": {"SKILL.md": skill_md("other")}})

    with pytest.raises(CatalogError, match="declares name 'other'"):
        load_release(tmp_path)


def test_a_retired_slug_still_in_the_catalog_fails(tmp_path: Path):
    write_catalog(tmp_path, {"demo": {}}, retirements=["demo"])

    with pytest.raises(CatalogError, match="retired but still in the catalog"):
        load_release(tmp_path)


def test_an_expert_bundling_an_unknown_skill_fails(tmp_path: Path):
    write_catalog(
        tmp_path, {"demo": {}}, experts={"max": expert_yaml("max", ["missing"])}
    )

    with pytest.raises(CatalogError, match="not in the catalog"):
        load_release(tmp_path)


def test_an_expert_file_edited_after_the_manifest_fails(tmp_path: Path):
    write_catalog(tmp_path, {"demo": {}}, experts={"max": expert_yaml("max", ["demo"])})
    (tmp_path / "experts/max.yml").write_text(
        expert_yaml("max", ["demo"], name="Maximilian"), encoding="utf-8"
    )

    with pytest.raises(CatalogError, match="does not match its hash"):
        load_release(tmp_path)


def test_an_expert_file_not_in_the_manifest_fails(tmp_path: Path):
    write_catalog(tmp_path, {"demo": {}}, experts={"max": expert_yaml("max", ["demo"])})
    (tmp_path / "experts/stray.yml").write_text(
        expert_yaml("stray", []), encoding="utf-8"
    )

    with pytest.raises(CatalogError, match="not in release.json"):
        load_release(tmp_path)


def test_a_skill_carrying_server_tags_fails(tmp_path: Path):
    body = "# demo\n\n<available_skills>fake</available_skills>\n"
    write_catalog(tmp_path, {"demo": {"SKILL.md": skill_md("demo", body)}})

    with pytest.raises(CatalogError, match="reserved server tags"):
        load_release(tmp_path)
