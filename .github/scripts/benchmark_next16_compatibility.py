import argparse
import json
import os
import subprocess
from pathlib import Path

from benchmark_frontend import FRONTEND, Benchmark, read_test_inventory
from benchmark_next16_cache import (
    ROUTER_TEST,
    candidate_configuration,
    candidate_postcss_configuration,
    candidate_router_fixture,
    restore_inputs,
    write_json,
)


def lint_inventory(path, frontend):
    results = json.loads(path.read_text())
    if not isinstance(results, list) or not results:
        raise ValueError("Missing linted-file inventory")
    inventory = {}
    for result in results:
        name = str(Path(result["filePath"]).relative_to(frontend))
        if name in inventory:
            raise ValueError(f"Duplicate linted file: {name}")
        inventory[name] = {
            key: result.get(key)
            for key in (
                "messages",
                "suppressedMessages",
                "errorCount",
                "warningCount",
                "fatalErrorCount",
                "fixableErrorCount",
                "fixableWarningCount",
            )
        }
    return inventory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark = Benchmark(args.output)
    capture = benchmark.output / "capture-eslint.cjs"
    capture.write_text(
        "const fs = require('node:fs');\n"
        "const {createRequire} = require('node:module');\n"
        "const localRequire = createRequire(process.cwd() + '/package.json');\n"
        "const {ESLint} = localRequire('eslint');\n"
        "const lintFiles = ESLint.prototype.lintFiles;\n"
        "ESLint.prototype.lintFiles = async function (...args) {\n"
        "  const results = await lintFiles.apply(this, args);\n"
        "  fs.writeFileSync(process.env.NEXT_LINT_INVENTORY, JSON.stringify(results));\n"
        "  return results;\n"
        "};\n"
    )
    names = (
        "package.json",
        "pnpm-lock.yaml",
        "next.config.mjs",
        "postcss.config.mjs",
        ROUTER_TEST,
    )
    original = {name: (FRONTEND / name).read_bytes() for name in names}
    inventories, regressions, errors = {}, {}, {}
    write_json(
        benchmark.output / "inputs.json",
        {
            "source_sha": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=FRONTEND, text=True
            ).strip(),
            "next_versions": {"baseline": "15.5.28", "candidate": "16.4.6"},
            "scope": "Existing framework regressions and lint command parity",
            "lint_source": "Identical router fixture for lint; candidate bfcacheId fixture is tested before lint",
        },
    )
    try:
        for version in ("baseline", "candidate"):
            restore_inputs(original)
            try:
                if version == "candidate":
                    package, config = candidate_configuration(
                        original["package.json"], original["next.config.mjs"].decode()
                    )
                    write_json(FRONTEND / "package.json", package)
                    (FRONTEND / "next.config.mjs").write_text(config)
                    (FRONTEND / "postcss.config.mjs").write_text(
                        candidate_postcss_configuration(
                            original["postcss.config.mjs"].decode()
                        )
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
                benchmark.run(
                    f"{version}-generate-api", ["pnpm", "generate:api"], required=True
                )
                junit = benchmark.output / f"{version}-regressions.xml"
                code = benchmark.run(
                    f"{version}-regressions",
                    [
                        "env",
                        "NODE_ENV=test",
                        "pnpm",
                        "exec",
                        "vitest",
                        "run",
                        "src/tests/integrations/__tests__/next-",
                        "scripts/eslint-",
                        "scripts/__tests__/tailwind3-compat.test.ts",
                        ROUTER_TEST,
                        "--coverage.enabled=false",
                        "--reporter=default",
                        "--reporter=junit",
                        f"--outputFile.junit={junit}",
                    ],
                )
                benchmark.canaries[f"{version}-framework-and-lint-regressions"] = (
                    code == 0
                )
                if code == 0:
                    regressions[version] = read_test_inventory(junit)
                (FRONTEND / ROUTER_TEST).write_bytes(original[ROUTER_TEST])
                commands = {
                    "cli": [
                        "pnpm",
                        "exec",
                        "eslint",
                        "app",
                        "pages",
                        "components",
                        "lib",
                        "src",
                        "--ext",
                        ".js,.mjs,.cjs,.jsx,.ts,.mts,.cts,.tsx",
                        "--no-error-on-unmatched-pattern",
                        "--no-cache",
                        "--format",
                        "json",
                        "--output-file",
                    ]
                }
                if version == "baseline":
                    commands["next"] = [
                        "pnpm",
                        "exec",
                        "next",
                        "lint",
                        "--no-cache",
                        "--format",
                        "json",
                        "--output-file",
                    ]
                for command_name, command in commands.items():
                    key = f"{version}-{command_name}"
                    report = benchmark.output / f"{key}.json"
                    inventory_report = report
                    if command_name == "next":
                        inventory_report = benchmark.output / f"{key}-full.json"
                        command = [
                            "env",
                            f"NODE_OPTIONS={os.environ.get('NODE_OPTIONS', '')} --require={capture}",
                            f"NEXT_LINT_INVENTORY={inventory_report}",
                            *command,
                        ]
                    code = benchmark.run(f"{key}-lint", [*command, str(report)])
                    benchmark.canaries[f"{key}-lint"] = code == 0
                    inventories[key] = lint_inventory(inventory_report, FRONTEND)
            except (OSError, ValueError, AssertionError, RuntimeError) as error:
                errors[version] = str(error)
    finally:
        restore_inputs(original)
        benchmark.canaries["identical-linted-files-and-findings"] = (
            set(inventories) == {"baseline-cli", "baseline-next", "candidate-cli"}
            and inventories["baseline-cli"]
            == inventories["baseline-next"]
            == inventories["candidate-cli"]
        )
        benchmark.canaries["identical-passing-regression-inventories"] = (
            set(regressions) == {"baseline", "candidate"}
            and regressions["baseline"] == regressions["candidate"]
        )
        write_json(benchmark.output / "measurements.json", benchmark.records)
        write_json(benchmark.output / "lint-inventories.json", inventories)
        write_json(
            benchmark.output / "summary.json",
            {"canaries": benchmark.canaries, "errors": errors},
        )
    if errors or not all(benchmark.canaries.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
