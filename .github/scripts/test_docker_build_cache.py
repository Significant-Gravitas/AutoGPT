import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "workflows/scripts/docker-ci-fix-compose-build-cache.py"
)


class BuildCacheTests(unittest.TestCase):
    def configure(self, *flags):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "compose.yml"
            path.write_text(
                yaml.safe_dump(
                    {
                        "services": {
                            "rest": {
                                "build": {
                                    "dockerfile": "autogpt_platform/backend/Dockerfile",
                                    "target": "server",
                                }
                            },
                            "worker": {
                                "build": {
                                    "dockerfile": "autogpt_platform/backend/Dockerfile",
                                    "target": "server",
                                }
                            },
                            "frontend": {
                                "build": {
                                    "dockerfile": "autogpt_platform/frontend/Dockerfile",
                                    "target": "prod",
                                }
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--source",
                    str(path),
                    "--cache-image",
                    "ghcr.io/example/cache",
                    *flags,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return yaml.safe_load(path.read_text(encoding="utf-8"))["services"]

    def test_default_only_reads_registry_and_reuses_duplicate_build(self):
        services = self.configure()
        self.assertNotIn("build", services["worker"])
        self.assertEqual(services["worker"]["image"], services["rest"]["image"])
        for service in ("rest", "frontend"):
            build = services[service]["build"]
            self.assertEqual(len(build["cache_from"]), 1)
            self.assertTrue(build["cache_from"][0].startswith("type=registry,"))
            self.assertNotIn("cache_to", build)

    def test_branch_writer_cannot_enable_shared_registry_writes(self):
        services = self.configure("--gha-cache", "--write-gha-cache")
        scopes = set()
        for service in ("rest", "frontend"):
            build = services[service]["build"]
            self.assertEqual(len(build["cache_from"]), 2)
            self.assertEqual(len(build["cache_to"]), 1)
            self.assertTrue(build["cache_to"][0].startswith("type=gha,version=2,"))
            self.assertIn("ignore-error=true", build["cache_to"][0])
            self.assertIn("timeout=1m", build["cache_to"][0])
            scopes.add(build["cache_from"][1])
        self.assertEqual(len(scopes), 2)

    def test_branch_read_does_not_grant_write(self):
        services = self.configure("--gha-cache")
        for service in ("rest", "frontend"):
            self.assertEqual(len(services[service]["build"]["cache_from"]), 2)
            self.assertNotIn("cache_to", services[service]["build"])

    def test_trusted_writer_can_seed_both_caches(self):
        services = self.configure("--gha-cache", "--write-gha-cache", "--write-cache")
        for service in ("rest", "frontend"):
            writers = services[service]["build"]["cache_to"]
            self.assertEqual(len(writers), 2)
            self.assertTrue(writers[0].startswith("type=registry,"))
            self.assertTrue(writers[1].startswith("type=gha,"))


if __name__ == "__main__":
    unittest.main()
