import tempfile
import unittest
from pathlib import Path

from cache_prisma_client import (
    INPUTS,
    MANIFEST,
    REQUIRED,
    cache_key,
    record,
    restore,
    stage,
    valid,
)


class PrismaClientCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.package = self.root / "prisma"
        self.package.mkdir()
        for name in REQUIRED:
            (self.package / name).write_text("generated source\n")
        for name in INPUTS:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("generation input\n")

    def test_every_generation_input_invalidates_the_key(self):
        baseline = cache_key(self.root, "runtime")
        for name in INPUTS:
            with self.subTest(name=name):
                path = self.root / name
                path.write_text("changed input\n")
                self.assertNotEqual(cache_key(self.root, "runtime"), baseline)
                path.write_text("generation input\n")

    def test_runtime_changes_invalidate_the_key(self):
        self.assertNotEqual(cache_key(self.root, "3.12"), cache_key(self.root, "3.13"))

    def test_missing_generation_input_fails_instead_of_using_a_partial_key(self):
        (self.root / INPUTS[0]).unlink()
        with self.assertRaises(FileNotFoundError):
            cache_key(self.root, "runtime")

    def test_complete_client_is_reused_only_with_its_input_key(self):
        record(self.package, "key")
        self.assertTrue(valid(self.package, "key"))
        self.assertFalse(valid(self.package, "different"))

    def test_changed_source_rejects_the_restored_client(self):
        record(self.package, "key")
        (self.package / "types.py").write_text("stale generated types\n")
        self.assertFalse(valid(self.package, "key"))

    def test_missing_or_empty_generated_files_reject_the_restored_client(self):
        for name in REQUIRED:
            with self.subTest(name=name):
                record(self.package, "key")
                path = self.package / name
                path.unlink()
                self.assertFalse(valid(self.package, "key"))
                path.touch()
                self.assertFalse(valid(self.package, "key"))
                path.write_text("generated source\n")

    def test_extra_source_rejects_the_restored_client(self):
        record(self.package, "key")
        (self.package / "unexpected.py").write_text("unexpected module\n")
        self.assertFalse(valid(self.package, "key"))

    def test_missing_or_malformed_manifest_is_a_cache_miss(self):
        self.assertFalse(valid(self.package, "key"))
        (self.package / MANIFEST).write_text("not JSON")
        self.assertFalse(valid(self.package, "key"))

    def test_incomplete_generation_cannot_be_recorded(self):
        (self.package / "types.pyi").unlink()
        with self.assertRaises(ValueError):
            record(self.package, "key")

    def test_invalid_cached_source_does_not_touch_fresh_install(self):
        cached = self.root / "cache"
        stage(self.package, cached, "key")
        (cached / "client.py").write_text("damaged source\n")
        before = {p.name: p.read_bytes() for p in self.package.iterdir()}
        self.assertFalse(restore(self.package, cached, "key"))
        self.assertEqual(
            before, {p.name: p.read_bytes() for p in self.package.iterdir()}
        )

    def test_generated_client_and_bytecode_survive_cache_round_trip(self):
        cached = self.root / "cache"
        bytecode = self.package / "__pycache__" / "types.cpython-312.pyc"
        bytecode.parent.mkdir()
        bytecode.write_bytes(b"bytecode")
        stage(self.package, cached, "key")
        (self.package / "types.py").unlink()
        bytecode.unlink()
        self.assertTrue(restore(self.package, cached, "key"))
        self.assertEqual((self.package / "types.py").read_text(), "generated source\n")
        self.assertEqual(bytecode.read_bytes(), b"bytecode")

    def test_fresh_generation_replaces_invalid_cache_contents(self):
        cached = self.root / "cache"
        cached.mkdir()
        (cached / "unexpected.py").write_text("stale source\n")
        stage(self.package, cached, "key")
        self.assertFalse((cached / "unexpected.py").exists())
        self.assertTrue(valid(cached, "key"))


if __name__ == "__main__":
    unittest.main()
