import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from benchmark_next16_image_cache import consume_cache, validate_members


class ImageCacheBoundaryTests(unittest.TestCase):
    def test_only_cache_directories_and_regular_files_are_accepted(self):
        directory = tarfile.TarInfo("cache")
        directory.type = tarfile.DIRTYPE
        validate_members([directory, tarfile.TarInfo("cache/turbopack/task")])

    def test_links_and_paths_outside_the_cache_are_rejected(self):
        for name in ("/cache/file", "cache/../../source", "server.js", "cache\\file"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_members([tarfile.TarInfo(name)])
        for kind in (
            tarfile.SYMTYPE,
            tarfile.LNKTYPE,
            tarfile.CHRTYPE,
            tarfile.FIFOTYPE,
        ):
            member = tarfile.TarInfo("cache/task")
            member.type = kind
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_members([member])

    def test_wrong_revision_and_corrupt_archive_fail_before_running_build_tools(self):
        with tempfile.TemporaryDirectory(
            prefix="autogpt-image-cache-test-"
        ) as temporary:
            directory = Path(temporary)
            (directory / "compiler-cache.tar.zst").write_bytes(b"invalid archive")
            probe = SimpleNamespace(run=Mock(), output=directory)
            for identity in (
                {"source_sha": "another-revision"},
                {"source_sha": "expected"},
            ):
                (directory / "manifest.json").write_text(
                    json.dumps({"identity": identity, "archive_sha256": "wrong-hash"})
                )
                with self.subTest(identity=identity), patch(
                    "benchmark_next16_image_cache.identity",
                    return_value={"source_sha": "expected"},
                ), self.assertRaisesRegex(ValueError, "identity or integrity"):
                    consume_cache(probe, directory, "cold")
                probe.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
