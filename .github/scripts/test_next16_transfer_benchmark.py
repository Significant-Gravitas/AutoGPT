import copy
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from benchmark_next16_transfer import INPUTS, cache_member, digest, validate_payload


class NextCacheTransferTests(unittest.TestCase):
    def test_cache_round_trip_rejects_files_outside_compiler_cache(self):
        for name, kind in (
            ("cache/../../source.ts", tarfile.REGTYPE),
            ("standalone/server.js", tarfile.REGTYPE),
            ("/cache/absolute", tarfile.REGTYPE),
            ("cache/link", tarfile.SYMTYPE),
            ("cache/hard-link", tarfile.LNKTYPE),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                archive_bytes = io.BytesIO()
                with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
                    safe = tarfile.TarInfo("cache/compiler-input")
                    safe.size = 5
                    archive.addfile(safe, io.BytesIO(b"cache"))
                    unsafe = tarfile.TarInfo(name)
                    unsafe.type = kind
                    unsafe.linkname = "../source.ts"
                    archive.addfile(unsafe)
                archive_bytes.seek(0)
                with tarfile.open(fileobj=archive_bytes, mode="r|") as archive:
                    with self.assertRaises(ValueError):
                        archive.extractall(directory, filter=cache_member)
                self.assertEqual(
                    (Path(directory) / "cache/compiler-input").read_bytes(), b"cache"
                )

    def test_transfer_accepts_only_matching_inputs_and_untampered_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory)
            (payload / "inputs").mkdir()
            for name in INPUTS:
                (payload / "inputs" / name).write_text(name)
            archive = payload / "cache.tar.zst"
            archive.write_bytes(b"compressed cache")
            expected = {"source_sha": "commit-a", "node": "24.22.1", "arch": "x86_64"}
            manifest = {
                "identity": expected,
                "inputs": {name: digest(payload / "inputs" / name) for name in INPUTS},
                "archive_sha256": digest(archive),
                "build": {
                    "routes": {
                        "app-paths": [
                            "/_global-error/page",
                            "/_not-found/page",
                            "/home/page",
                        ],
                        "pages": ["/500"],
                    }
                },
            }
            (payload / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(validate_payload(payload, expected), manifest)
            for field in expected:
                with self.subTest(field=field), self.assertRaisesRegex(
                    ValueError, "inputs differ"
                ):
                    validate_payload(payload, {**expected, field: "different"})
            for name in INPUTS:
                path = payload / "inputs" / name
                path.write_text("different")
                with self.subTest(name=name), self.assertRaisesRegex(
                    ValueError, "input hash"
                ):
                    validate_payload(payload, expected)
                path.write_text(name)
            archive.write_bytes(b"corrupted cache")
            with self.assertRaisesRegex(ValueError, "archive hash"):
                validate_payload(payload, expected)
            archive.write_bytes(b"compressed cache")
            incomplete = copy.deepcopy(manifest)
            del incomplete["inputs"]["pnpm-lock.yaml"]
            (payload / "manifest.json").write_text(json.dumps(incomplete))
            with self.assertRaisesRegex(ValueError, "input inventory"):
                validate_payload(payload, expected)


if __name__ == "__main__":
    unittest.main()
