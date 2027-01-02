import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

import check_lockfile_unchanged
from check_lockfile_unchanged import compare_lockfiles, parse_dep_node


def _lockfile(
    *,
    packages_extra: str = "",
    resolver_key: str = "eslint-import-resolver-typescript@3.10.1(eslint-plugin-import@2.32.0)(eslint@8.57.1)",
    utils_key: str = (
        "eslint-module-utils@2.14.0"
        "(@typescript-eslint/parser@8.73.0(eslint@8.57.1)(typescript@5.9.3))"
        "(eslint-import-resolver-node@0.3.10)"
        "(eslint-import-resolver-typescript@3.10.1)"
        "(eslint@8.57.1)"
    ),
    utils_resolver_dep: str = "3.10.1(eslint-plugin-import@2.32.0)(eslint@8.57.1)",
    config_next_resolver_dep: str = "3.10.1(eslint-plugin-import@2.32.0)(eslint@8.57.1)",
    plugin_import_utils_dep: str = (
        "2.14.0"
        "(@typescript-eslint/parser@8.73.0(eslint@8.57.1)(typescript@5.9.3))"
        "(eslint-import-resolver-node@0.3.10)"
        "(eslint-import-resolver-typescript@3.10.1)"
        "(eslint@8.57.1)"
    ),
    plugin_import_key: str = (
        "eslint-plugin-import@2.32.0"
        "(@typescript-eslint/parser@8.73.0(eslint@8.57.1)(typescript@5.9.3))"
        "(eslint-import-resolver-typescript@3.10.1)"
        "(eslint@8.57.1)"
    ),
    extra_snapshot: str = "",
    settings_line: str = "  autoInstallPeers: true",
    integrity: str = "sha512-abc",
) -> str:
    return (
        "lockfileVersion: '9.0'\n"
        "\n"
        "settings:\n"
        f"{settings_line}\n"
        "\n"
        "packages:\n"
        "\n"
        "  eslint-import-resolver-typescript@3.10.1:\n"
        f"    resolution: {{integrity: {integrity}}}\n"
        f"{packages_extra}"
        "\n"
        "snapshots:\n"
        "\n"
        "  eslint-config-next@15.5.29(eslint@8.57.1)(typescript@5.9.3):\n"
        "    dependencies:\n"
        f"      eslint-import-resolver-typescript: {config_next_resolver_dep}\n"
        f"      eslint-plugin-import: {plugin_import_key.split('@', 1)[1]}\n"
        "\n"
        f"  {resolver_key}:\n"
        "    optionalDependencies:\n"
        f"      eslint-plugin-import: {plugin_import_key.split('@', 1)[1]}\n"
        "\n"
        f"  {utils_key}:\n"
        "    optionalDependencies:\n"
        f"      eslint-import-resolver-typescript: {utils_resolver_dep}\n"
        "\n"
        f"  {plugin_import_key}:\n"
        "    dependencies:\n"
        f"      eslint-module-utils: {plugin_import_utils_dep}\n"
        f"{extra_snapshot}"
    )


EXPANDED_PLUGIN_IMPORT = (
    "eslint-plugin-import@2.32.0"
    "(@typescript-eslint/parser@8.73.0(eslint@8.57.1)(typescript@5.9.3))"
    "(eslint@8.57.1)"
)
EXPANDED_RESOLVER_KEY = (
    f"eslint-import-resolver-typescript@3.10.1({EXPANDED_PLUGIN_IMPORT})(eslint@8.57.1)"
)
EXPANDED_RESOLVER_DEP = f"3.10.1({EXPANDED_PLUGIN_IMPORT})(eslint@8.57.1)"
EXPANDED_UTILS_KEY = (
    "eslint-module-utils@2.14.0"
    "(@typescript-eslint/parser@8.73.0(eslint@8.57.1)(typescript@5.9.3))"
    "(eslint-import-resolver-node@0.3.10)"
    f"({EXPANDED_RESOLVER_KEY})"
    "(eslint@8.57.1)"
)
EXPANDED_UTILS_DEP = EXPANDED_UTILS_KEY.removeprefix("eslint-module-utils@")


class CheckLockfileUnchangedTests(unittest.TestCase):
    def test_accepts_identical_lockfiles(self) -> None:
        text = _lockfile()
        self.assertIsNone(compare_lockfiles(text, text))

    def test_accepts_issue_18417_cyclic_peer_expansion_both_directions(self) -> None:
        short = _lockfile()
        expanded = _lockfile(
            resolver_key=EXPANDED_RESOLVER_KEY,
            utils_key=EXPANDED_UTILS_KEY,
            utils_resolver_dep=EXPANDED_RESOLVER_DEP,
            config_next_resolver_dep=EXPANDED_RESOLVER_DEP,
            plugin_import_utils_dep=EXPANDED_UTILS_DEP,
        )
        self.assertIsNone(compare_lockfiles(short, expanded))
        self.assertIsNone(compare_lockfiles(expanded, short))

    def test_rejects_package_integrity_change(self) -> None:
        before = _lockfile(integrity="sha512-abc")
        after = _lockfile(integrity="sha512-evil")
        self.assertIsNotNone(compare_lockfiles(before, after))

    def test_rejects_settings_change(self) -> None:
        before = _lockfile(settings_line="  autoInstallPeers: true")
        after = _lockfile(settings_line="  autoInstallPeers: false")
        self.assertIsNotNone(compare_lockfiles(before, after))

    def test_rejects_added_snapshot(self) -> None:
        before = _lockfile()
        after = _lockfile(extra_snapshot="\n  evil@1.0.0: {}\n")
        self.assertIsNotNone(compare_lockfiles(before, after))

    def test_rejects_changed_version_inside_expanded_peer_suffix(self) -> None:
        wrong_parser = (
            "eslint-plugin-import@2.32.0"
            "(@typescript-eslint/parser@8.74.0(eslint@8.57.1)(typescript@5.9.3))"
            "(eslint@8.57.1)"
        )
        wrong_key = (
            f"eslint-import-resolver-typescript@3.10.1({wrong_parser})(eslint@8.57.1)"
        )
        wrong_dep = f"3.10.1({wrong_parser})(eslint@8.57.1)"
        before = _lockfile()
        after = _lockfile(
            resolver_key=wrong_key,
            config_next_resolver_dep=wrong_dep,
            utils_resolver_dep=wrong_dep,
        )
        self.assertIsNotNone(compare_lockfiles(before, after))

    def test_rejects_non_cyclic_peer_expansion_or_missing_peer(self) -> None:
        # Dropping eslint@8.57.1 (not an ancestor cycle back-edge) must fail.
        missing_eslint = (
            "eslint-import-resolver-typescript@3.10.1"
            "(eslint-plugin-import@2.32.0(@typescript-eslint/parser@8.73.0(eslint@8.57.1)(typescript@5.9.3)))"
            "(eslint@8.57.1)"
        )
        before = _lockfile()
        after = _lockfile(
            resolver_key=missing_eslint,
            config_next_resolver_dep=missing_eslint.removeprefix(
                "eslint-import-resolver-typescript@"
            ),
            utils_resolver_dep=missing_eslint.removeprefix(
                "eslint-import-resolver-typescript@"
            ),
        )
        self.assertIsNotNone(compare_lockfiles(before, after))

    def test_rejects_changing_top_level_snapshot_key_to_bare_version(self) -> None:
        before = _lockfile()
        after = _lockfile(plugin_import_key="eslint-plugin-import@2.32.0")
        self.assertIsNotNone(compare_lockfiles(before, after))

    def test_rejects_real_dependency_change_in_same_snapshot(self) -> None:
        before = _lockfile()
        after = _lockfile(
            resolver_key=EXPANDED_RESOLVER_KEY,
            config_next_resolver_dep="3.10.2(eslint-plugin-import@2.32.0)(eslint@8.57.1)",
        )
        self.assertIsNotNone(compare_lockfiles(before, after))

    def test_rejects_dropping_non_cyclic_peer_to_bare(self) -> None:
        non_cyclic_extra = (
            "\n"
            "  leaf@1.0.0(eslint@8.57.1): {}\n"
            "\n"
            "  holder@1.0.0(leaf@1.0.0(eslint@8.57.1)): {}\n"
        )
        dropped_extra = (
            "\n  leaf@1.0.0(eslint@8.57.1): {}\n\n  holder@1.0.0(leaf@1.0.0): {}\n"
        )
        before = _lockfile(extra_snapshot=non_cyclic_extra)
        after = _lockfile(extra_snapshot=dropped_extra)
        self.assertIsNotNone(compare_lockfiles(before, after))

    def test_rejects_sibling_variant_cycle_false_match(self) -> None:
        # X@1(Y@1) has no path back to P@1/W@1; only sibling X@1(Z@1) reaches
        # them via Z@1. Test both dependency root and nested peer suffix.
        def lock(p_x_dep: str, w_x_peer: str = "x@1.0.0") -> str:
            return (
                "lockfileVersion: '9.0'\n"
                "\n"
                "snapshots:\n"
                "\n"
                "  p@1.0.0:\n"
                "    dependencies:\n"
                f"      x: {p_x_dep}\n"
                "\n"
                f"  w@1.0.0({w_x_peer}): {{}}\n"
                "\n"
                "  x@1.0.0(y@1.0.0): {}\n"
                "\n"
                "  x@1.0.0(z@1.0.0):\n"
                "    dependencies:\n"
                "      z: 1.0.0\n"
                "\n"
                "  y@1.0.0: {}\n"
                "\n"
                "  z@1.0.0:\n"
                "    dependencies:\n"
                "      p: 1.0.0\n"
                "      w: 1.0.0\n"
            )

        self.assertIsNotNone(compare_lockfiles(lock("1.0.0"), lock("1.0.0(y@1.0.0)")))
        self.assertIsNotNone(compare_lockfiles(lock("1.0.0(y@1.0.0)"), lock("1.0.0")))
        self.assertIsNotNone(
            compare_lockfiles(
                lock("1.0.0", "x@1.0.0"), lock("1.0.0", "x@1.0.0(y@1.0.0)")
            )
        )
        self.assertIsNotNone(
            compare_lockfiles(
                lock("1.0.0", "x@1.0.0(y@1.0.0)"), lock("1.0.0", "x@1.0.0")
            )
        )

    def test_rejects_shortened_dependency_root_ref_to_different_variant(self) -> None:
        # a@1.0.0 -> b: 1.0.0(c@1.0.0) (uses leaf@1.0.0) must not match
        # b: 1.0.0 (uses leaf@2.0.0) even though b@1.0.0(c@1.0.0) depends on a@1.0.0.
        def lock(b_ref: str) -> str:
            return (
                "lockfileVersion: '9.0'\n"
                "\n"
                "snapshots:\n"
                "\n"
                "  a@1.0.0:\n"
                "    dependencies:\n"
                f"      b: {b_ref}\n"
                "\n"
                "  b@1.0.0:\n"
                "    dependencies:\n"
                "      leaf: 2.0.0\n"
                "\n"
                "  b@1.0.0(c@1.0.0):\n"
                "    dependencies:\n"
                "      a: 1.0.0\n"
                "      leaf: 1.0.0\n"
                "\n"
                "  c@1.0.0: {}\n"
                "  leaf@1.0.0: {}\n"
                "  leaf@2.0.0: {}\n"
            )

        self.assertIsNotNone(compare_lockfiles(lock("1.0.0(c@1.0.0)"), lock("1.0.0")))
        self.assertIsNotNone(compare_lockfiles(lock("1.0.0"), lock("1.0.0(c@1.0.0)")))

    def test_rejects_cycle_reaching_different_ancestor_variant(self) -> None:
        # CodeRabbit's terminal-variant counterexample:
        # a@1(y@1) vs a@1(y@1(z@1)) where z@1 reaches a@1(q@1), NOT a@1(y@1).
        def lock(a_y_peer: str) -> str:
            return (
                "lockfileVersion: '9.0'\n"
                "\n"
                "snapshots:\n"
                "\n"
                f"  a@1.0.0({a_y_peer}): {{}}\n"
                "\n"
                "  a@1.0.0(q@1.0.0): {}\n"
                "\n"
                "  y@1.0.0(z@1.0.0):\n"
                "    dependencies:\n"
                "      z: 1.0.0\n"
                "\n"
                "  z@1.0.0:\n"
                "    dependencies:\n"
                "      a: 1.0.0(q@1.0.0)\n"
            )

        self.assertIsNotNone(
            compare_lockfiles(lock("y@1.0.0"), lock("y@1.0.0(z@1.0.0)"))
        )
        self.assertIsNotNone(
            compare_lockfiles(lock("y@1.0.0(z@1.0.0)"), lock("y@1.0.0"))
        )

    def test_rejects_bare_ref_omitting_non_ancestor_peer(self) -> None:
        # CodeRabbit's w@1/x@1 counterexample:
        # w@1(x@1) vs w@1(x@1(y@1)) where y is NOT an ancestor of x, even
        # though x@1(y@1) reaches w@1(x@1) through y@1.
        def lock(x_ref: str) -> str:
            return (
                "lockfileVersion: '9.0'\n"
                "\n"
                "snapshots:\n"
                "\n"
                "  root@1.0.0:\n"
                "    dependencies:\n"
                f"      w: {x_ref}\n"
                "\n"
                "  w@1.0.0(x@1.0.0):\n"
                "    dependencies:\n"
                "      leaf: 1.0.0\n"
                "\n"
                "  w@1.0.0(x@1.0.0(y@1.0.0)):\n"
                "    dependencies:\n"
                "      leaf: 2.0.0\n"
                "\n"
                "  x@1.0.0(y@1.0.0):\n"
                "    dependencies:\n"
                "      y: 1.0.0\n"
                "\n"
                "  y@1.0.0:\n"
                "    dependencies:\n"
                "      w: 1.0.0(x@1.0.0)\n"
                "\n"
                "  leaf@1.0.0: {}\n"
                "  leaf@2.0.0: {}\n"
            )

        self.assertIsNotNone(
            compare_lockfiles(lock("1.0.0(x@1.0.0)"), lock("1.0.0(x@1.0.0(y@1.0.0))"))
        )
        self.assertIsNotNone(
            compare_lockfiles(lock("1.0.0(x@1.0.0(y@1.0.0))"), lock("1.0.0(x@1.0.0)"))
        )

    def test_quote_only_snapshot_key_does_not_seed_verified_rewrite(self) -> None:
        # CodeRabbit's identity-pair counterexample:
        # A quote-only change on a@1.0.0(b@1.0.0) must still be accepted on its
        # own, but must NOT record (a(b), a(b)) as a verified rewrite that lets
        # root's h switch between h(a) and h(a(b)).
        def lock(a_key: str, h_ref: str) -> str:
            return (
                "lockfileVersion: '9.0'\n"
                "\n"
                "snapshots:\n"
                "\n"
                "  root@1.0.0:\n"
                "    dependencies:\n"
                f"      h: {h_ref}\n"
                "\n"
                "  h@1.0.0(a@1.0.0):\n"
                "    dependencies:\n"
                "      leaf: 1.0.0\n"
                "\n"
                "  h@1.0.0(a@1.0.0(b@1.0.0)):\n"
                "    dependencies:\n"
                "      leaf: 2.0.0\n"
                "\n"
                f"  {a_key}:\n"
                "    dependencies:\n"
                "      b: 1.0.0\n"
                "\n"
                "  b@1.0.0: {}\n"
                "  leaf@1.0.0: {}\n"
                "  leaf@2.0.0: {}\n"
            )

        # Quote-only change on its own is still accepted.
        self.assertIsNone(
            compare_lockfiles(
                lock("a@1.0.0(b@1.0.0)", "1.0.0(a@1.0.0)"),
                lock("'a@1.0.0(b@1.0.0)'", "1.0.0(a@1.0.0)"),
            )
        )
        # Quote-only change combined with h(a) <-> h(a(b)) must be rejected.
        self.assertIsNotNone(
            compare_lockfiles(
                lock("a@1.0.0(b@1.0.0)", "1.0.0(a@1.0.0)"),
                lock("'a@1.0.0(b@1.0.0)'", "1.0.0(a@1.0.0(b@1.0.0))"),
            )
        )
        self.assertIsNotNone(
            compare_lockfiles(
                lock("a@1.0.0(b@1.0.0)", "1.0.0(a@1.0.0(b@1.0.0))"),
                lock("'a@1.0.0(b@1.0.0)'", "1.0.0(a@1.0.0)"),
            )
        )

    def test_verified_rewrite_does_not_authorize_unrelated_bare_variant(self) -> None:
        # CodeRabbit's non-identity rewrite counterexample:
        # A genuine a(b) -> a(b(c)) rewrite must NOT authorize root's h to
        # switch between h(a) and h(a(b(c))).
        def lock(a_key: str, b_a_ref: str, h_ref: str) -> str:
            return (
                "lockfileVersion: '9.0'\n"
                "\n"
                "snapshots:\n"
                "\n"
                "  a@1.0.0: {}\n"
                "\n"
                f"  {a_key}: {{}}\n"
                "\n"
                "  b@1.0.0(a@1.0.0)(c@1.0.0):\n"
                "    dependencies:\n"
                f"      a: {b_a_ref}\n"
                "\n"
                "  c@1.0.0: {}\n"
                "\n"
                "  h@1.0.0(a@1.0.0):\n"
                "    dependencies:\n"
                "      leaf: 1.0.0\n"
                "\n"
                "  h@1.0.0(a@1.0.0(b@1.0.0(c@1.0.0))):\n"
                "    dependencies:\n"
                "      leaf: 2.0.0\n"
                "\n"
                "  leaf@1.0.0: {}\n"
                "  leaf@2.0.0: {}\n"
                "\n"
                "  root@1.0.0:\n"
                "    dependencies:\n"
                f"      h: {h_ref}\n"
            )

        before = lock("a@1.0.0(b@1.0.0)", "1.0.0(b@1.0.0)", "1.0.0(a@1.0.0)")
        after = lock(
            "a@1.0.0(b@1.0.0(c@1.0.0))",
            "1.0.0(b@1.0.0(c@1.0.0))",
            "1.0.0(a@1.0.0(b@1.0.0(c@1.0.0)))",
        )
        self.assertIsNotNone(compare_lockfiles(before, after))
        self.assertIsNotNone(compare_lockfiles(after, before))

        # Also reject when a snapshot key itself renames h(a) -> h(a(b(c)))
        # while referencing a(b) -> a(b(c)) in its own dependencies.
        def snapshot_key_lock(
            a_key: str, b_a_ref: str, h_key: str, *, include_bare_a: bool = True
        ) -> str:
            bare_a = "  a@1.0.0: {}\n\n" if include_bare_a else ""
            return (
                "lockfileVersion: '9.0'\n"
                "\n"
                "snapshots:\n"
                "\n"
                f"{bare_a}"
                f"  {a_key}: {{}}\n"
                "\n"
                "  b@1.0.0(a@1.0.0)(c@1.0.0):\n"
                "    dependencies:\n"
                f"      a: {b_a_ref}\n"
                "\n"
                "  c@1.0.0: {}\n"
                "\n"
                f"  {h_key}:\n"
                "    dependencies:\n"
                f"      a: {b_a_ref}\n"
            )

        snap_before = snapshot_key_lock(
            "a@1.0.0(b@1.0.0)", "1.0.0(b@1.0.0)", "h@1.0.0(a@1.0.0)"
        )
        snap_after = snapshot_key_lock(
            "a@1.0.0(b@1.0.0(c@1.0.0))",
            "1.0.0(b@1.0.0(c@1.0.0))",
            "h@1.0.0(a@1.0.0(b@1.0.0(c@1.0.0)))",
        )
        self.assertIsNotNone(compare_lockfiles(snap_before, snap_after))
        self.assertIsNotNone(compare_lockfiles(snap_after, snap_before))

        # Without a peerless a@1.0.0 sibling, rejection must reach
        # _variant_key_reaches_ancestor instead of returning early on the
        # bare-sibling guard in _matches_verified_rewrite.
        no_bare_before = snapshot_key_lock(
            "a@1.0.0(b@1.0.0)",
            "1.0.0(b@1.0.0)",
            "h@1.0.0(a@1.0.0)",
            include_bare_a=False,
        )
        no_bare_after = snapshot_key_lock(
            "a@1.0.0(b@1.0.0(c@1.0.0))",
            "1.0.0(b@1.0.0(c@1.0.0))",
            "h@1.0.0(a@1.0.0(b@1.0.0(c@1.0.0)))",
            include_bare_a=False,
        )
        orig_reaches = check_lockfile_unchanged._variant_key_reaches_ancestor
        for left, right, expected_before_key, expected_ancestor_key in (
            (
                no_bare_before,
                no_bare_after,
                "a@1.0.0(b@1.0.0)",
                "h@1.0.0(a@1.0.0)",
            ),
            (
                no_bare_after,
                no_bare_before,
                "a@1.0.0(b@1.0.0(c@1.0.0))",
                "h@1.0.0(a@1.0.0(b@1.0.0(c@1.0.0)))",
            ),
        ):
            calls: list[tuple[str, frozenset[str]]] = []

            def spy_reaches(
                variant_key: str,
                ancestor_variant_keys: frozenset[str],
                graph: dict[str, set[tuple[str, str]]],
                _calls: list[tuple[str, frozenset[str]]] = calls,
            ) -> bool:
                _calls.append((variant_key, ancestor_variant_keys))
                return orig_reaches(variant_key, ancestor_variant_keys, graph)

            with mock.patch.object(
                check_lockfile_unchanged,
                "_variant_key_reaches_ancestor",
                side_effect=spy_reaches,
            ):
                self.assertIsNotNone(compare_lockfiles(left, right))
            self.assertIn(
                (expected_before_key, frozenset({expected_ancestor_key})), calls
            )

    def test_main_rejects_git_diff_error_status(self) -> None:
        def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            cmd = tuple(args)
            if cmd == ("git", "diff", "--exit-code", "--", "package.json"):
                return subprocess.CompletedProcess(args, 0, "", "")
            if cmd == ("git", "diff", "--exit-code", "--", "pnpm-lock.yaml"):
                return subprocess.CompletedProcess(
                    args, 128, "", "fatal: bad object HEAD\n"
                )
            raise AssertionError(f"unexpected subprocess call: {args!r}")

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.object(
                check_lockfile_unchanged.subprocess, "run", side_effect=fake_run
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = check_lockfile_unchanged.main()

        self.assertEqual(code, 1)
        self.assertIn("fatal: bad object HEAD", stderr.getvalue())

    def test_main_rejects_crlf_diff_outside_snapshots(self) -> None:
        lf_lock = _lockfile()
        crlf_lock = lf_lock.replace("\n", "\r\n")
        self.assertIsNotNone(compare_lockfiles(lf_lock, crlf_lock))
        self.assertIsNotNone(compare_lockfiles(crlf_lock, lf_lock))

        def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            cmd = tuple(args)
            if cmd == ("git", "diff", "--exit-code", "--", "package.json"):
                return subprocess.CompletedProcess(args, 0, "", "")
            if cmd == ("git", "diff", "--exit-code", "--", "pnpm-lock.yaml"):
                return subprocess.CompletedProcess(args, 1, "diff\n", "")
            if cmd == ("git", "ls-files", "--full-name", "--", "pnpm-lock.yaml"):
                return subprocess.CompletedProcess(args, 0, "pnpm-lock.yaml\n", "")
            if cmd == ("git", "show", "HEAD:pnpm-lock.yaml"):
                return subprocess.CompletedProcess(
                    args, 0, lf_lock.encode("utf-8"), b""
                )
            raise AssertionError(f"unexpected subprocess call: {args!r}")

        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "pnpm-lock.yaml").write_bytes(crlf_lock.encode("utf-8"))
            stdout = io.StringIO()
            stderr = io.StringIO()
            try:
                os.chdir(tmpdir)
                with (
                    mock.patch.object(
                        check_lockfile_unchanged.subprocess, "run", side_effect=fake_run
                    ),
                    redirect_stdout(stdout),
                    redirect_stderr(stderr),
                ):
                    code = check_lockfile_unchanged.main()
            finally:
                os.chdir(orig_cwd)

        self.assertEqual(code, 1)
        self.assertIn("changed before the snapshots section", stderr.getvalue())

    def test_rejects_concrete_bare_variant_in_direct_cycle_fallback(self) -> None:
        # Switching root's dependency between two existing concrete w snapshots
        # (with different leaf versions) must be rejected in either direction,
        # both with and without a peerless x@1.0.0 snapshot.
        def lock(w_ref: str, cycle_w_ref: str, *, include_bare_x: bool = True) -> str:
            bare_x = "  x@1.0.0: {}\n" if include_bare_x else ""
            return (
                "lockfileVersion: '9.0'\n"
                "\n"
                "snapshots:\n"
                "\n"
                "  root@1.0.0:\n"
                "    dependencies:\n"
                f"      w: {w_ref}\n"
                "\n"
                "  w@1.0.0(x@1.0.0):\n"
                "    dependencies:\n"
                "      leaf: 1.0.0\n"
                "\n"
                "  w@1.0.0(x@1.0.0(y@1.0.0)):\n"
                "    dependencies:\n"
                "      leaf: 2.0.0\n"
                "\n"
                f"{bare_x}"
                "  x@1.0.0(y@1.0.0): {}\n"
                "  x@1.0.0(w@1.0.0)(y@1.0.0):\n"
                "    dependencies:\n"
                f"      w: {cycle_w_ref}\n"
                "\n"
                "  y@1.0.0: {}\n"
                "  leaf@1.0.0: {}\n"
                "  leaf@2.0.0: {}\n"
            )

        for include_bare_x in (True, False):
            with self.subTest(include_bare_x=include_bare_x):
                self.assertIsNotNone(
                    compare_lockfiles(
                        lock(
                            "1.0.0(x@1.0.0)",
                            "1.0.0(x@1.0.0)",
                            include_bare_x=include_bare_x,
                        ),
                        lock(
                            "1.0.0(x@1.0.0(y@1.0.0))",
                            "1.0.0(x@1.0.0)",
                            include_bare_x=include_bare_x,
                        ),
                    )
                )
                self.assertIsNotNone(
                    compare_lockfiles(
                        lock(
                            "1.0.0(x@1.0.0(y@1.0.0))",
                            "1.0.0(x@1.0.0(y@1.0.0))",
                            include_bare_x=include_bare_x,
                        ),
                        lock(
                            "1.0.0(x@1.0.0)",
                            "1.0.0(x@1.0.0(y@1.0.0))",
                            include_bare_x=include_bare_x,
                        ),
                    )
                )

    def test_rejects_quoted_key_variant_body_swap(self) -> None:
        # Two existing w variants must not swap leaf dependencies when raw keys
        # change quoting while snapshot and importer references stay unchanged.
        def lock(
            *, quoted_w: bool, swap_leaves: bool, include_importer: bool = False
        ) -> str:
            q = "'" if quoted_w else ""
            leaf1, leaf2 = ("2.0.0", "1.0.0") if swap_leaves else ("1.0.0", "2.0.0")
            importers = (
                "importers:\n"
                "  .:\n"
                "    dependencies:\n"
                "      w:\n"
                "        specifier: 1.0.0\n"
                "        version: 1.0.0(x@1.0.0)\n"
                "\n"
                if include_importer
                else ""
            )
            return (
                "lockfileVersion: '9.0'\n"
                "\n"
                f"{importers}"
                "snapshots:\n"
                "\n"
                "  root@1.0.0:\n"
                "    dependencies:\n"
                "      w: 1.0.0(x@1.0.0)\n"
                "\n"
                f"  {q}w@1.0.0(x@1.0.0){q}:\n"
                "    dependencies:\n"
                f"      leaf: {leaf1}\n"
                "\n"
                f"  {q}w@1.0.0(x@1.0.0(y@1.0.0)){q}:\n"
                "    dependencies:\n"
                f"      leaf: {leaf2}\n"
                "\n"
                "  x@1.0.0(w@1.0.0)(y@1.0.0):\n"
                "    dependencies:\n"
                "      w: 1.0.0(x@1.0.0)\n"
                "\n"
                "  y@1.0.0:\n"
                "    dependencies:\n"
                "      w: 1.0.0(x@1.0.0(y@1.0.0))\n"
                "\n"
                "  leaf@1.0.0: {}\n"
                "  leaf@2.0.0: {}\n"
            )

        for include_importer in (False, True):
            with self.subTest(include_importer=include_importer):
                before = lock(
                    quoted_w=True, swap_leaves=False, include_importer=include_importer
                )
                after = lock(
                    quoted_w=False, swap_leaves=True, include_importer=include_importer
                )
                self.assertIsNotNone(compare_lockfiles(before, after))
                self.assertIsNotNone(compare_lockfiles(after, before))

        # Quote-only change without swapping bodies must still be accepted.
        self.assertIsNone(
            compare_lockfiles(
                lock(quoted_w=True, swap_leaves=False, include_importer=True),
                lock(quoted_w=False, swap_leaves=False, include_importer=True),
            )
        )

    def test_validate_dependency_bijection_rejects_remap_and_stale_ref(self) -> None:
        # Defense-in-depth checks directly against _validate_dependency_bijection.
        parse = check_lockfile_unchanged.parse_snapshots
        before = parse(
            [
                "  w@1.0.0(x@1.0.0):\n",
                "    dependencies:\n",
                "      leaf: 1.0.0\n",
                "  w@1.0.0(x@1.0.0(y@1.0.0)):\n",
                "    dependencies:\n",
                "      leaf: 2.0.0\n",
                "  root@1.0.0:\n",
                "    dependencies:\n",
                "      w: 1.0.0(x@1.0.0)\n",
            ]
        )
        swapped_after = parse(
            [
                "  w@1.0.0(x@1.0.0(y@1.0.0)):\n",
                "    dependencies:\n",
                "      leaf: 1.0.0\n",
                "  w@1.0.0(x@1.0.0):\n",
                "    dependencies:\n",
                "      leaf: 2.0.0\n",
                "  root@1.0.0:\n",
                "    dependencies:\n",
                "      w: 1.0.0(x@1.0.0)\n",
            ]
        )
        reason = check_lockfile_unchanged._validate_dependency_bijection(
            list(zip(before, swapped_after))
        )
        self.assertIsNotNone(reason)
        self.assertIn("existing canonical snapshot key", reason or "")

        stale_before = parse(
            [
                "  a@1.0.0(b@1.0.0): {}\n",
                "  root@1.0.0:\n",
                "    dependencies:\n",
                "      a: 1.0.0(b@1.0.0)\n",
            ]
        )
        stale_after = parse(
            [
                "  a@1.0.0(b@1.0.0(c@1.0.0)): {}\n",
                "  root@1.0.0:\n",
                "    dependencies:\n",
                "      a: 1.0.0(b@1.0.0)\n",
            ]
        )
        stale_reason = check_lockfile_unchanged._validate_dependency_bijection(
            list(zip(stale_before, stale_after))
        )
        self.assertIsNotNone(stale_reason)
        self.assertIn("still references remapped snapshot", stale_reason or "")

    def test_rejects_duplicate_transitive_peer_dependencies_section(self) -> None:
        single = (
            "lockfileVersion: '9.0'\n"
            "\n"
            "snapshots:\n"
            "\n"
            "  a@1.0.0:\n"
            "    transitivePeerDependencies:\n"
            "      - x\n"
            "      - y\n"
        )
        split = (
            "lockfileVersion: '9.0'\n"
            "\n"
            "snapshots:\n"
            "\n"
            "  a@1.0.0:\n"
            "    transitivePeerDependencies:\n"
            "      - x\n"
            "    transitivePeerDependencies:\n"
            "      - y\n"
        )
        trailing_empty = (
            "lockfileVersion: '9.0'\n"
            "\n"
            "snapshots:\n"
            "\n"
            "  a@1.0.0:\n"
            "    transitivePeerDependencies:\n"
            "      - x\n"
            "      - y\n"
            "    transitivePeerDependencies:\n"
        )
        with self.assertRaisesRegex(ValueError, "duplicate section"):
            compare_lockfiles(split, single)
        with self.assertRaisesRegex(ValueError, "duplicate section"):
            compare_lockfiles(trailing_empty, single)

    def test_rejects_aliased_v9_dep_switch_between_concrete_snapshots(self) -> None:
        # Lockfile v9 writes aliased deps in snapshots: as `alias: name@ver(...)`
        # without an `npm:` prefix. parse_dep_ref must resolve those to the real
        # target snapshot key so the bijection check catches switches.
        def lock(root_dep_key: str, w_ref: str) -> str:
            return (
                "lockfileVersion: '9.0'\n"
                "\n"
                "snapshots:\n"
                "\n"
                "  root@1.0.0:\n"
                "    dependencies:\n"
                f"      {root_dep_key}: {w_ref}\n"
                "\n"
                "  w@1.0.0(x@1.0.0(p@1.0.0)):\n"
                "    dependencies:\n"
                "      leaf: 1.0.0\n"
                "\n"
                "  w@1.0.0(x@1.0.0(p@1.0.0(q@1.0.0))):\n"
                "    dependencies:\n"
                "      leaf: 2.0.0\n"
                "\n"
                "  p@1.0.0(q@1.0.0)(x@1.0.0):\n"
                "    dependencies:\n"
                "      x: 1.0.0(p@1.0.0)\n"
                "\n"
                "  leaf@1.0.0: {}\n"
                "  leaf@2.0.0: {}\n"
            )

        before = lock("walias", "w@1.0.0(x@1.0.0(p@1.0.0))")
        after = lock("walias", "w@1.0.0(x@1.0.0(p@1.0.0(q@1.0.0)))")
        self.assertIsNotNone(compare_lockfiles(before, after))
        self.assertIsNotNone(compare_lockfiles(after, before))

    def test_parse_dep_ref_handles_v9_aliases_and_versions(self) -> None:
        parse_ref = check_lockfile_unchanged.parse_dep_ref
        self.assertEqual(
            parse_ref("web-vitals-soft-navs", "web-vitals@6.2.1").base,
            "web-vitals@6.2.1",
        )
        scoped = parse_ref("my-alias", "@scope/pkg@1.2.3(a@1.0.0)")
        self.assertEqual(scoped.base, "@scope/pkg@1.2.3")
        self.assertEqual(scoped.peers[0].base, "a@1.0.0")
        self.assertEqual(
            parse_ref("my-alias", "npm:@scope/pkg@1.2.3").base, "@scope/pkg@1.2.3"
        )
        self.assertEqual(parse_ref("plain", "1.0.0(peer@2.0.0)").base, "plain@1.0.0")
        self.assertEqual(
            parse_ref("git-pkg", "git+ssh://git@github.com/org/repo").base,
            "git-pkg@git+ssh://git@github.com/org/repo",
        )
        self.assertEqual(parse_ref("bad-alias", "@@1.0.0").base, "bad-alias@@@1.0.0")

    def test_parse_dep_node_handles_scoped_and_nested(self) -> None:
        node = parse_dep_node("'@scope/pkg@1.2.3(a@1.0.0(b@2.0.0))(c@3.0.0)'")
        self.assertEqual(node.base, "@scope/pkg@1.2.3")
        self.assertEqual(len(node.peers), 2)
        self.assertEqual(node.peers[0].base, "a@1.0.0")
        self.assertEqual(node.peers[0].peers[0].base, "b@2.0.0")
        self.assertEqual(node.peers[1].base, "c@3.0.0")


if __name__ == "__main__":
    unittest.main()
