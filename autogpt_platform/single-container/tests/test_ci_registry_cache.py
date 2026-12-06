import importlib.util
import os
import re
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

SCRIPT = (
    Path(__file__).resolve().parents[3] / ".github/scripts/single_container_cache.py"
)
SPEC = importlib.util.spec_from_file_location("single_container_cache", SCRIPT)
cache = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cache)
IMAGE = "ghcr.io/example/appliance-cache"


class RegistryCacheTests(unittest.TestCase):
    def settings(self, event, ref="refs/heads/dev", arch="amd64", **kwargs):
        return cache.cache_settings(event, ref, IMAGE, arch, **kwargs)

    def test_absent_branch_seed_uses_only_the_shared_cache(self):
        for event in ("pull_request", "workflow_dispatch"):
            with self.subTest(event=event):
                settings = self.settings(event, head_ref="ci-speed")
                self.assertEqual(
                    [line for line in settings if ".cache-from=" in line],
                    [f"single-container.cache-from=type=registry,ref={IMAGE}:v4-amd64"],
                )

    def test_seeded_branch_is_the_only_cache_import(self):
        for arch in ("amd64", "arm64"):
            with self.subTest(arch=arch):
                exists = Mock(return_value=True)
                settings = self.settings(
                    "pull_request", arch=arch, head_ref="ci-speed", cache_exists=exists
                )
                exists.assert_called_once()
                (reference,) = exists.call_args.args
                self.assertIn(":v4-branch-", reference)
                self.assertTrue(reference.endswith(f"-{arch}"))
                self.assertEqual(
                    settings,
                    [f"single-container.cache-from=type=registry,ref={reference}"],
                )

    def test_probe_failure_uses_shared_cache_and_preserves_branch_export(self):
        exists = Mock(return_value=False)
        settings = self.settings("workflow_dispatch", cache_exists=exists)
        exists.assert_called_once()
        self.assertEqual(
            [line for line in settings if ".cache-from=" in line],
            [f"single-container.cache-from=type=registry,ref={IMAGE}:v4-amd64"],
        )
        self.assertEqual(len([line for line in settings if ".cache-to=" in line]), 1)
        self.assertIn(
            "single-container.cache-to=type=registry,ref=" + exists.call_args.args[0],
            settings[-1],
        )

    def test_registry_probe_handles_unavailable_registries(self):
        for error in (OSError("unavailable"), subprocess.TimeoutExpired("docker", 10)):
            with self.subTest(error=type(error).__name__):
                with patch("subprocess.run", side_effect=error):
                    self.assertFalse(cache.registry_cache_exists(f"{IMAGE}:missing"))

    def test_script_uses_the_registry_probe_to_select_one_cache(self):
        for returncode in (0, 1):
            with self.subTest(
                returncode=returncode
            ), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "output"
                environment = {
                    "GITHUB_EVENT_NAME": "pull_request",
                    "GITHUB_REF": "refs/pull/1/merge",
                    "GITHUB_HEAD_REF": "ci-speed",
                    "GITHUB_OUTPUT": str(output),
                    "BUILD_CACHE_IMAGE": IMAGE,
                    "BUILD_CACHE_ARCH": "amd64",
                }
                with patch.dict(os.environ, environment, clear=True), patch(
                    "subprocess.run",
                    return_value=subprocess.CompletedProcess([], returncode),
                ) as probe:
                    runpy.run_path(str(SCRIPT), run_name="__main__")
                probe.assert_called_once()
                actual = output.read_text()
                self.assertEqual(actual.count("single-container.cache-from="), 1)
                self.assertNotIn("cache-to", actual)
                if returncode == 0:
                    self.assertIn(":v4-branch-", actual)
                else:
                    self.assertIn(f"ref={IMAGE}:v4-amd64", actual)

    def test_pull_requests_read_but_never_write_registry_cache(self):
        self.assertEqual(
            self.settings("pull_request", "refs/pull/1/merge"),
            [f"single-container.cache-from=type=registry,ref={IMAGE}:v4-amd64"],
        )
        self.assertFalse(
            any("cache-to" in s for s in self.settings("pull_request", arch="arm64"))
        )

    def test_only_pull_requests_tolerate_a_failed_cache_login(self):
        workflow = (
            SCRIPT.parents[1] / "workflows/platform-single-container-docker.yml"
        ).read_text(encoding="utf-8")
        login = workflow.split("      - name: Authenticate to GHCR build cache\n", 1)[
            1
        ].split("      - name:", 1)[0]
        self.assertIn(
            "continue-on-error: ${{ github.event_name == 'pull_request' }}", login
        )
        self.assertNotIn("if:", login)

    def test_pull_request_reads_its_manually_seeded_branch_without_writing(self):
        for arch in ("amd64", "arm64"):
            manual = self.settings(
                "workflow_dispatch",
                "refs/heads/ci-speed",
                arch,
                cache_exists=lambda ref: True,
            )
            pull_request = cache.cache_settings(
                "pull_request",
                "refs/pull/1/merge",
                IMAGE,
                arch,
                head_ref="ci-speed",
                cache_exists=lambda ref: True,
            )
            self.assertEqual(
                pull_request, [line for line in manual if ".cache-from=" in line]
            )
            other_branch = cache.cache_settings(
                "pull_request",
                "refs/pull/2/merge",
                IMAGE,
                arch,
                head_ref="another-branch",
                cache_exists=lambda ref: True,
            )
            self.assertNotEqual(pull_request[0], other_branch[0])
            self.assertEqual(len(pull_request), 1)
            self.assertEqual(len(other_branch), 1)

    def test_head_ref_does_not_change_release_cache_policy(self):
        self.assertEqual(
            cache.cache_settings(
                "release", "refs/tags/v1", IMAGE, "amd64", head_ref="ci-speed"
            ),
            self.settings("release", "refs/tags/v1"),
        )

    def test_only_dev_push_writes_the_shared_validation_cache(self):
        settings = self.settings("push")
        self.assertIn(
            f"single-container.cache-to=type=registry,ref={IMAGE}:v4-amd64,mode=max,oci-mediatypes=true,image-manifest=false,ignore-error=true",
            settings,
        )
        self.assertFalse(
            any("cache-to" in s for s in self.settings("push", "refs/heads/test"))
        )

    def test_dispatch_cache_is_stable_branch_scoped_and_never_shared_cache(self):
        for ref in ("refs/heads/dev", "refs/heads/test"):
            settings = self.settings("workflow_dispatch", ref)
            writes = [s for s in settings if "cache-to" in s]
            self.assertEqual(len(writes), 1)
            self.assertIn(":v4-branch-", writes[0])
            self.assertIn("mode=max", writes[0])
            self.assertIn("ignore-error=true", writes[0])
            self.assertIn(
                f"single-container.cache-from=type=registry,ref={IMAGE}:v4-amd64",
                settings,
            )
            self.assertEqual(settings, self.settings("workflow_dispatch", ref))
        self.assertNotEqual(
            self.settings("workflow_dispatch", "refs/heads/one"),
            self.settings("workflow_dispatch", "refs/heads/two"),
        )

    def test_only_the_final_bake_target_reads_the_validation_cache(self):
        # The helper targets' stages are part of the single-container build, so
        # they are still served from its cache. A helper reading the cache
        # itself can own the shared import, and its short-lived session then
        # breaks the final build's layer pulls ("no active session").
        bake = (
            SCRIPT.parents[2] / "autogpt_platform/single-container/docker-bake.hcl"
        ).read_text(encoding="utf-8")
        final = bake.split('target "single-container" {', 1)[1].split("\n}", 1)[0]
        block = re.search(r"^\s*contexts\s*=\s*\{(.*?)^\s*\}", final, re.M | re.S)
        self.assertIsNotNone(block, final)
        contexts = dict(
            re.findall(r'^\s*([\w-]+)\s*=\s*"target:([^"]+)"', block[1], re.MULTILINE)
        )
        self.assertEqual(
            contexts,
            {
                "autogpt-backend-base": "backend-server-base",
                "autogpt-backend": "backend-server",
            },
        )
        for event in ("push", "pull_request", "workflow_dispatch"):
            settings = self.settings(event)
            self.assertIn(
                f"single-container.cache-from=type=registry,ref={IMAGE}:v4-amd64",
                settings,
            )
            self.assertTrue(
                all(s.startswith("single-container.") for s in settings), settings
            )

    def test_validation_cache_reads_are_architecture_scoped(self):
        settings = self.settings("release", "refs/tags/v1")
        self.assertTrue(all("cache-from" in s and ":v4-amd64" in s for s in settings))
        self.assertTrue(
            all(":v4-arm64" in s for s in self.settings("release", arch="arm64"))
        )

    def test_release_digest_build_does_not_trust_writable_ci_cache(self):
        workflow = (
            SCRIPT.parents[1] / "workflows/platform-single-container-docker.yml"
        ).read_text(encoding="utf-8")
        release_job = workflow.split("  publish-platform-digests:", 1)[1].split(
            "  publish-manifest:", 1
        )[0]
        self.assertNotIn("cache-from", release_job)
        self.assertNotIn("cache-to", release_job)
        self.assertNotIn("GHCR", release_job)
        self.assertNotIn("packages:", release_job)

    def test_only_non_release_builds_move_frontend_checks_to_the_parallel_job(self):
        workflow = (
            SCRIPT.parents[1] / "workflows/platform-single-container-docker.yml"
        ).read_text(encoding="utf-8")
        frontend = workflow.split("  frontend-checks:", 1)[1].split(
            "  authorize-publication:", 1
        )[0]
        self.assertIn("if: github.event_name != 'release'", frontend)
        self.assertNotIn("continue-on-error", frontend)
        self.assertIn("run: pnpm generate:api", frontend)
        self.assertIn(
            "run: python3 ../../.github/scripts/frontend_typecheck.py", frontend
        )
        self.assertIn("run: pnpm exec next lint", frontend)
        validation = workflow.split("  build-and-scan:", 1)[1].split(
            "  publish-platform-digests:", 1
        )[0]
        self.assertIn(
            "single-container.args.NEXT_SKIP_BUILD_CHECKS=${{ github.event_name != 'release' }}",
            validation,
        )
        publication = workflow.split("  publish-platform-digests:", 1)[1]
        self.assertNotIn("NEXT_SKIP_BUILD_CHECKS", publication)
        dockerfile = (
            SCRIPT.parents[2] / "autogpt_platform/single-container/Dockerfile"
        ).read_text(encoding="utf-8")
        self.assertIn("ARG NEXT_SKIP_BUILD_CHECKS=false", dockerfile)
