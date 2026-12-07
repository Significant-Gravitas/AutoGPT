import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from benchmark_frontend import FRONTEND, Benchmark
from benchmark_frontend_builds import build_report, reset_output

MARKER = "ci_next_cache_invalidation_882fdb3feb"
ROUTER_TEST = "src/app/(platform)/PlatformChrome/__tests__/searchParamRenders.test.tsx"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def candidate_configuration(package, config):
    package = json.loads(package)
    assert package["dependencies"]["next"] == "15.5.28"
    package["dependencies"]["next"] = "16.4.6"
    patches = package["pnpm"]["patchedDependencies"]
    assert patches.pop("next@~15.5.28") == "patches/next@15.5.28.patch"
    if not patches:
        del package["pnpm"]["patchedDependencies"]
    package["pnpm"].pop("//next", None)
    anchor = "const skipSentryPlugin ="
    assert config.count(anchor) == 1
    config = config.replace(
        anchor,
        "delete nextConfig.eslint;\n"
        "nextConfig.reactCompiler = nextConfig.experimental.reactCompiler;\n"
        "delete nextConfig.experimental.reactCompiler;\n"
        "nextConfig.experimental.turbopackFileSystemCacheForBuild = true;\n\n" + anchor,
    )
    return package, config


def candidate_postcss_configuration(config):
    original = 'createRequire(import.meta.url).resolve(\n  "./postcss.tailwind3-compat.cjs",\n)'
    assert config.count(original) == 1
    return config.replace(
        'import { createRequire } from "node:module";',
        'import { resolve } from "node:path";',
    ).replace(original, 'resolve("postcss.tailwind3-compat.cjs")')


def candidate_router_fixture(content):
    anchor = b"const router = {\n"
    assert content.count(anchor) == 1
    return content.replace(anchor, anchor + b'  bfcacheId: "ci-next16-router",\n')


def application_routes(routes, version):
    assert set(routes) == {"app-paths", "pages"}
    app_paths = list(routes["app-paths"])
    assert "/_not-found/page" in app_paths
    if version == "baseline":
        assert routes["pages"] == ["/_app", "/_document", "/_error"]
        assert "/_global-error/page" not in app_paths
    elif version == "candidate":
        assert routes["pages"] == ["/500"]
        assert app_paths.count("/_global-error/page") == 1
        app_paths.remove("/_global-error/page")
    else:
        raise ValueError(f"Unknown Next version: {version}")
    return app_paths


def marker_present():
    return any(
        MARKER in path.read_text(encoding="utf-8")
        for path in (FRONTEND / ".next/static").rglob("*.js")
    )


def restore_inputs(original):
    for name, content in original.items():
        path = FRONTEND / name
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", choices=("baseline", "candidate"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark = Benchmark(args.output, mode="builds")
    names = (
        "package.json",
        "pnpm-lock.yaml",
        "next.config.mjs",
        "postcss.config.mjs",
        "tsconfig.json",
        "src/lib/keyboard.ts",
        ROUTER_TEST,
    )
    original = {name: (FRONTEND / name).read_bytes() for name in names}
    next_env = FRONTEND / "next-env.d.ts"
    original["next-env.d.ts"] = next_env.read_bytes() if next_env.exists() else None
    source = FRONTEND / "src/lib/keyboard.ts"
    probe = FRONTEND / "src/__ci_next16_type_probe.ts"
    assert not probe.exists()
    routes, errors = [], {}
    versions = [args.first, "candidate" if args.first == "baseline" else "baseline"]
    write_json(
        benchmark.output / "inputs.json",
        {
            "order": versions,
            "source_sha": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "input_hashes": {
                name: hashlib.sha256(content).hexdigest()
                if content is not None
                else None
                for name, content in original.items()
            },
            "next_versions": {"baseline": "15.5.28", "candidate": "16.4.6"},
            "scope": "Native compiler experiment; no Docker transfer or whole-PR claim",
        },
    )
    try:
        for version in versions:
            restore_inputs(original)
            reset_output(FRONTEND, keep_cache=False)
            try:
                if version == "candidate":
                    package, config = candidate_configuration(
                        original["package.json"],
                        original["next.config.mjs"].decode("utf-8"),
                    )
                    write_json(FRONTEND / "package.json", package)
                    (FRONTEND / "next.config.mjs").write_text(config, encoding="utf-8")
                    (FRONTEND / "postcss.config.mjs").write_text(
                        candidate_postcss_configuration(
                            original["postcss.config.mjs"].decode("utf-8")
                        ),
                        encoding="utf-8",
                    )
                    (FRONTEND / ROUTER_TEST).write_bytes(
                        candidate_router_fixture(original[ROUTER_TEST])
                    )
                benchmark.run(
                    f"{version}-install",
                    [
                        "pnpm",
                        "install",
                        "--frozen-lockfile"
                        if version == "baseline"
                        else "--no-frozen-lockfile",
                        "--prefer-offline",
                        "--prod=false",
                    ],
                    required=True,
                )
                benchmark.run(
                    f"{version}-installed-version",
                    ["node", "-e", "console.log(require('next/package.json').version)"],
                    required=True,
                )
                expected = "15.5.28" if version == "baseline" else "16.4.6"
                assert (
                    benchmark.output / f"{version}-installed-version.log"
                ).read_text().strip() == expected
                for name in (
                    "package.json",
                    "pnpm-lock.yaml",
                    "next.config.mjs",
                    "postcss.config.mjs",
                ):
                    shutil.copy2(
                        FRONTEND / name, benchmark.output / f"{version}-{name}"
                    )
                shutil.copy2(
                    FRONTEND / ROUTER_TEST,
                    benchmark.output / f"{version}-router-fixture.tsx",
                )
                benchmark.run(
                    f"{version}-generate-api", ["pnpm", "generate:api"], required=True
                )
                benchmark.run(
                    f"{version}-vad-assets",
                    ["pnpm", "run", "copy:vad-assets"],
                    required=True,
                )
                benchmark.run(
                    f"{version}-css-and-router-compatibility",
                    [
                        "env",
                        "NODE_ENV=test",
                        "pnpm",
                        "exec",
                        "vitest",
                        "run",
                        "scripts/__tests__/tailwind3-compat.test.ts",
                        ROUTER_TEST,
                        "--coverage.enabled=false",
                    ],
                    required=True,
                )
                for case in ("cold", "unchanged", "edited", "restored"):
                    reset_output(FRONTEND, keep_cache=case != "cold")
                    content = original["src/lib/keyboard.ts"]
                    if case == "edited":
                        needle = b"const IME_KEYCODE = 229;"
                        assert content.count(needle) == 1
                        content = content.replace(
                            needle,
                            f'const IME_KEYCODE = (console.info("{MARKER}"), 229);'.encode(),
                        )
                    source.write_bytes(content)
                    benchmark.run(
                        f"{version}-{case}",
                        ["pnpm", "exec", "next", "build", "--turbopack"],
                        required=True,
                    )
                    report = build_report(FRONTEND)
                    report["edited_marker_present"] = marker_present()
                    assert report["edited_marker_present"] == (case == "edited")
                    benchmark.records[-1].update(report)
                    routes.append(application_routes(report["routes"], version))
                source.write_bytes(original["src/lib/keyboard.ts"])
                type_command = [
                    "pnpm",
                    "exec",
                    "tsc",
                    "--noEmit",
                    "--incremental",
                    "false",
                    "--pretty",
                    "false",
                ]
                benchmark.run(f"{version}-types", type_command, required=True)
                probe.write_text(
                    'export const ciMustReject: number = "invalid";\n', encoding="utf-8"
                )
                try:
                    code = benchmark.run(f"{version}-types-negative", type_command)
                    log = (
                        benchmark.output / f"{version}-types-negative.log"
                    ).read_text()
                    benchmark.canaries[f"{version}-types-negative"] = (
                        code in (1, 2) and probe.name in log and "TS2322" in log
                    )
                finally:
                    probe.unlink(missing_ok=True)
            except (OSError, ValueError, AssertionError, RuntimeError) as error:
                errors[version] = str(error)
            finally:
                write_json(benchmark.output / "measurements.json", benchmark.records)
    finally:
        probe.unlink(missing_ok=True)
        restore_inputs(original)
        benchmark.canaries[
            "eight-builds-standalone-sourcemaps-and-source-invalidation"
        ] = (len(routes) == 8)
        benchmark.canaries[
            "identical-app-routes-and-required-framework-error-routes"
        ] = len(routes) == 8 and all(item == routes[0] for item in routes)
        benchmark.canaries["both-type-probes-executed"] = all(
            benchmark.canaries.get(f"{name}-types-negative", False)
            for name in ("baseline", "candidate")
        )
        write_json(
            benchmark.output / "summary.json",
            {"canaries": benchmark.canaries, "errors": errors},
        )
    if errors or not all(benchmark.canaries.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
