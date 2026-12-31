"""Release integrity and reference tests; no external accounts are used."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git("init", "--quiet")
        self.git("config", "core.autocrlf", "false")
        (self.root / "catalog.yml").write_text(
            "skills:\n  - slug: example\n    categories: [operations]\n    source: platform\n",
            encoding="utf-8", newline="\n",
        )
        package = self.root / "skills/example"
        package.mkdir(parents=True)
        (package / "SKILL.md").write_text(
            "---\nname: example\ndescription: An example\n---\nInstructions.\n",
            encoding="utf-8", newline="\n",
        )
        (package / "support.txt").write_bytes(b"preserve all bytes\n")
        (self.root / "experts").mkdir()
        self.write_expert("alex", ["example"])
        self.git("add", ".")
        self.manifest = {
            "schema_version": 3,
            "release_key": "test-release",
            "provenance": {"source": "test"},
            "executable_files": [],
            "retirements": [],
            "retired_experts": [],
        }

    def write_expert(self, key, skills):
        lines = [f"key: {key}", f"name: {key.title()}", "skills:"]
        lines += [f"- {slug}" for slug in skills]
        (self.root / "experts" / f"{key}.yml").write_text(
            "\n".join(lines) + "\n", encoding="utf-8", newline="\n",
        )

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.root), *args], check=True, capture_output=True
        ).stdout

    def test_complete_folder_passes(self):
        release.check(self.root, self.manifest)

    def test_unlisted_executable_fails(self):
        self.git("update-index", "--chmod=+x", "skills/example/support.txt")
        with self.assertRaisesRegex(release.ReleaseError, "example/support.txt"):
            release.check(self.root, self.manifest)
        self.manifest["executable_files"] = ["example/support.txt"]
        release.check(self.root, self.manifest)

    def test_listed_file_that_is_not_executable_fails(self):
        self.manifest["executable_files"] = ["example/support.txt"]
        with self.assertRaisesRegex(release.ReleaseError, "executable_files"):
            release.check(self.root, self.manifest)

    def test_removed_package_and_expert_need_a_retirement(self):
        self.git("-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "commit", "--quiet", "-m", "base")
        shutil.rmtree(self.root / "skills/example")
        (self.root / "experts/alex.yml").unlink()
        with self.assertRaisesRegex(release.ReleaseError, "experts/alex.yml, skills/example"):
            release.check(self.root, self.manifest, "HEAD")
        self.manifest["retirements"] = ["example"]
        with self.assertRaisesRegex(release.ReleaseError, "retired_experts: experts/alex.yml"):
            release.check(self.root, self.manifest, "HEAD")
        self.manifest["retired_experts"] = ["alex"]
        release.check(self.root, self.manifest, "HEAD")

    def test_active_skill_retirement_fails(self):
        self.manifest["retirements"] = ["example"]
        with self.assertRaisesRegex(release.ReleaseError, "still in the catalogue: skills/example"):
            release.check(self.root, self.manifest)

    def test_explicit_unassigned_retirement_is_valid(self):
        self.manifest["retirements"] = ["old-skill"]
        release.validate_manifest(self.manifest)

    def test_retired_expert_overlapping_experts_fails(self):
        self.manifest["retired_experts"] = ["alex"]
        with self.assertRaisesRegex(release.ReleaseError, "still in the catalogue: experts/alex.yml"):
            release.check(self.root, self.manifest)

    def test_retired_experts_must_be_sorted(self):
        self.manifest["retired_experts"] = ["zed", "blake"]
        with self.assertRaisesRegex(release.ReleaseError, "retired_experts must be sorted"):
            release.validate_manifest(self.manifest)

    def test_explicit_retired_expert_is_valid(self):
        self.manifest["retired_experts"] = ["blake"]
        release.check(self.root, self.manifest)

    def test_unknown_top_level_key_fails(self):
        self.manifest["environment"] = "production"
        with self.assertRaisesRegex(release.ReleaseError, "release must have exactly"):
            release.validate_manifest(self.manifest)

    def test_schema_version_2_fails(self):
        self.manifest["schema_version"] = 2
        with self.assertRaisesRegex(release.ReleaseError, "unsupported schema_version"):
            release.validate_manifest(self.manifest)


if __name__ == "__main__":
    unittest.main()
