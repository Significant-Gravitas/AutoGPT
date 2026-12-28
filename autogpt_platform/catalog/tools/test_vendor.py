"""Vendoring tests: no external accounts and no network are used."""

import shutil
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import vendor

SHA = "0123456789abcdef0123456789abcdef01234567"
SOURCE = "acme/demo-skills/skills/demo"
ENTRY = {"slug": "demo", "source": SOURCE, "license": "Apache-2.0"}
UPSTREAM_SKILL = (
    "---\nname: demo\ndescription: A demo skill\n---\n\n"
    "## Tool Integrations\n\nSee ../tools/REGISTRY.md.\n\n"
    "## Usage\n\nRun it.\n"
)


class VendorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.skills = self.root / "skills"
        self.skills.mkdir()
        for name in ("ROOT", "SKILLS_DIR"):
            patcher = mock.patch.object(
                vendor, name, self.root if name == "ROOT" else self.skills
            )
            patcher.start()
            self.addCleanup(patcher.stop)

    def serve(self, files: dict[str, bytes], *, fail_on: str | None = None) -> None:
        """Answer the tree and raw-content calls for one upstream skill folder."""
        # A tree path is repo-relative, so it carries the folder but not owner/repo.
        prefix = f"{'/'.join(SOURCE.split('/')[2:])}/"
        blobs = [
            {"path": prefix + relative, "type": "blob", "mode": "100644"}
            for relative in sorted(files)
        ]
        blobs.append({"path": "LICENSE", "type": "blob", "mode": "100644"})

        def tree(_owner: str, _repo: str):
            return SHA, blobs

        def get(url: str) -> bytes:
            relative = url.rsplit(f"/{SHA}/", 1)[-1]
            if relative.startswith(prefix):
                relative = relative[len(prefix) :]
            if fail_on is not None and relative.endswith(fail_on):
                raise urllib.error.URLError("upstream is unreachable")
            if relative not in files and relative != "LICENSE":
                raise AssertionError(f"unexpected fetch: {relative}")
            return files.get(relative, b"MIT License\n")

        mock.patch.object(vendor, "_tree", side_effect=tree).start()
        mock.patch.object(vendor, "_get", side_effect=get).start()
        self.addCleanup(mock.patch.stopall)

    def existing_skill(self, body: str = "the copy the catalogue ships\n") -> Path:
        target = self.skills / "demo"
        target.mkdir()
        (target / "SKILL.md").write_text(UPSTREAM_SKILL, encoding="utf-8", newline="\n")
        (target / "notes.txt").write_text(body, encoding="utf-8", newline="\n")
        return target

    def leftovers(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.name != "skills")

    def test_a_skill_that_cannot_be_parsed_leaves_the_shipped_copy_whole(self):
        target = self.existing_skill()
        self.serve({"SKILL.md": b"# no frontmatter here\n", "notes.txt": b"new\n"})
        with self.assertRaisesRegex(ValueError, "has no frontmatter"):
            vendor.vendor(ENTRY)
        self.assertEqual(
            (target / "SKILL.md").read_text(encoding="utf-8"), UPSTREAM_SKILL
        )
        self.assertEqual(
            (target / "notes.txt").read_text(encoding="utf-8"),
            "the copy the catalogue ships\n",
        )
        self.assertEqual(self.leftovers(), [])

    def test_a_fetch_that_fails_midway_leaves_the_shipped_copy_whole(self):
        target = self.existing_skill()
        self.serve(
            {"SKILL.md": UPSTREAM_SKILL.encode(), "notes.txt": b"new\n"},
            fail_on="notes.txt",
        )
        with self.assertRaises(urllib.error.URLError):
            vendor.vendor(ENTRY)
        self.assertTrue((target / "SKILL.md").is_file())
        self.assertEqual(
            (target / "notes.txt").read_text(encoding="utf-8"),
            "the copy the catalogue ships\n",
        )
        self.assertEqual(self.leftovers(), [])

    def test_a_successful_run_replaces_the_copy_and_records_where_it_came_from(self):
        self.existing_skill()
        self.serve(
            {
                "SKILL.md": UPSTREAM_SKILL.encode(),
                "notes.txt": b"new\n",
                "evals/case.md": b"drop me\n",
            }
        )
        vendor.vendor(ENTRY)
        target = self.skills / "demo"
        skill = (target / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("upstream_commit: " + SHA, skill)
        self.assertIn(f"source: acme/demo-skills", skill)
        self.assertIn("license: Apache-2.0", skill)
        self.assertNotIn("## Tool Integrations", skill)
        self.assertEqual((target / "notes.txt").read_bytes(), b"new\n")
        self.assertFalse((target / "evals").exists())
        self.assertEqual((target / "LICENSE").read_bytes(), b"MIT License\n")
        self.assertFalse((target / "previous").exists())
        self.assertEqual(self.leftovers(), [])


if __name__ == "__main__":
    unittest.main()
