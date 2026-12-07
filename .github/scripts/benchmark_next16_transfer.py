import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import time
from pathlib import Path, PurePosixPath

from benchmark_frontend import FRONTEND, Benchmark
from benchmark_frontend_builds import build_report, reset_output
from benchmark_next16_cache import (
    MARKER,
    application_routes,
    candidate_configuration,
    candidate_postcss_configuration,
    marker_present,
    restore_inputs,
    write_json,
)

INPUTS = (
    "package.json",
    "pnpm-lock.yaml",
    "next.config.mjs",
    "postcss.config.mjs",
    "tsconfig.json",
    "next-env.d.ts",
)
BUILD_ENV = (
    "NODE_ENV",
    "NEXT_PUBLIC_PW_TEST",
    "NEXT_PUBLIC_SOURCEMAPS",
    "NEXT_SKIP_BUILD_CHECKS",
    "NEXT_TELEMETRY_DISABLED",
    "NODE_OPTIONS",
)
NODE_IMAGE = "node:24.22.1-bookworm-slim@sha256:55fb5f5a527ea2c5c4a95f963e48ef90aa38c7b346054fdc8ee9957a2b55d205"


def container_build():
    return os.environ.get("NEXT_CACHE_PROBE_CONTAINER") == "1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity():
    def output(command):
        return subprocess.check_output(command, cwd=FRONTEND, text=True).strip()

    return {
        "source_sha": output(["git", "rev-parse", "HEAD"]),
        "os": platform.system(),
        "arch": platform.machine(),
        "node": output(["node", "--version"]),
        "pnpm": output(["pnpm", "--version"]),
        "build_env": {name: os.environ.get(name) for name in BUILD_ENV},
        "env_sha256": digest(FRONTEND / ".env"),
        "container_image": NODE_IMAGE if container_build() else None,
    }


def validate_payload(payload, expected):
    manifest = json.loads((payload / "manifest.json").read_text())
    if manifest["identity"] != expected:
        raise ValueError("Cache producer and consumer inputs differ")
    if set(manifest["inputs"]) != set(INPUTS):
        raise ValueError("Incomplete candidate input inventory")
    for name, expected_hash in manifest["inputs"].items():
        if digest(payload / "inputs" / name) != expected_hash:
            raise ValueError(f"Candidate input hash mismatch: {name}")
    if digest(payload / "cache.tar.zst") != manifest["archive_sha256"]:
        raise ValueError("Cache archive hash mismatch")
    application_routes(manifest["build"]["routes"], "candidate")
    return manifest


def cache_member(member, destination):
    parts = PurePosixPath(member.name).parts
    if (
        not parts
        or parts[0] != "cache"
        or ".." in parts
        or not (member.isdir() or member.isfile())
    ):
        raise ValueError(f"Unexpected compiler cache entry: {member.name}")
    return tarfile.data_filter(member, destination)


def restore_cache(payload):
    destination = FRONTEND / ".next"
    destination.mkdir(exist_ok=True)
    process = subprocess.Popen(
        ["zstd", "--decompress", "--stdout", str(payload / "cache.tar.zst")],
        stdout=subprocess.PIPE,
    )
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
            archive.extractall(destination, filter=cache_member)
    finally:
        process.stdout.close()
        code = process.wait(timeout=60)
    if code:
        raise RuntimeError(f"Compiler cache decompression failed: {code}")


def prepare(benchmark, *, frozen):
    benchmark.run(
        "install",
        [
            "pnpm",
            "install",
            "--frozen-lockfile" if frozen else "--no-frozen-lockfile",
            "--prod=false",
        ],
        required=True,
    )
    benchmark.run(
        "installed-version",
        ["node", "-e", "console.log(require('next/package.json').version)"],
        required=True,
    )
    assert (benchmark.output / "installed-version.log").read_text().strip() == "16.4.6"
    benchmark.run("generate-api", ["pnpm", "generate:api"], required=True)
    benchmark.run("vad-assets", ["pnpm", "run", "copy:vad-assets"], required=True)
    if container_build():
        benchmark.run(
            "pull-build-container", ["docker", "pull", NODE_IMAGE], required=True
        )


def build(benchmark, name, *, edited):
    command = ["pnpm", "exec", "next", "build", "--turbopack"]
    if container_build():
        command = [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--mount",
            f"type=bind,src={FRONTEND},dst=/app",
            "--workdir",
            "/app",
            "--env",
            "HOME=/tmp",
        ]
        for variable in BUILD_ENV:
            command.extend(["--env", variable])
        command.extend(
            [
                NODE_IMAGE,
                "node",
                "node_modules/next/dist/bin/next",
                "build",
                "--turbopack",
            ]
        )
    benchmark.run(name, command, required=True)
    report = build_report(FRONTEND)
    report["edited_marker_present"] = marker_present()
    if report["edited_marker_present"] != edited:
        raise ValueError(f"Stale source output in {name}")
    application_routes(report["routes"], "candidate")
    benchmark.records[-1].update(report)
    return report


def seed(benchmark, payload, original):
    package, config = candidate_configuration(
        original["package.json"], original["next.config.mjs"].decode()
    )
    write_json(FRONTEND / "package.json", package)
    (FRONTEND / "next.config.mjs").write_text(config)
    (FRONTEND / "postcss.config.mjs").write_text(
        candidate_postcss_configuration(original["postcss.config.mjs"].decode())
    )
    prepare(benchmark, frozen=False)
    reset_output(FRONTEND, keep_cache=False)
    report = build(benchmark, "seed-cold-build", edited=False)
    cache = FRONTEND / ".next/cache"
    if any(path.is_symlink() for path in cache.rglob("*")):
        raise ValueError("Compiler cache contains symlinks")
    payload.mkdir(parents=True, exist_ok=True)
    benchmark.run(
        "pack-cache",
        [
            "tar",
            "--zstd",
            "-cf",
            str(payload / "cache.tar.zst"),
            "-C",
            ".next",
            "cache",
        ],
        required=True,
    )
    (payload / "inputs").mkdir(exist_ok=True)
    for name in INPUTS:
        shutil.copy2(FRONTEND / name, payload / "inputs" / name)
    write_json(
        payload / "manifest.json",
        {
            "identity": identity(),
            "inputs": {name: digest(payload / "inputs" / name) for name in INPUTS},
            "archive_sha256": digest(payload / "cache.tar.zst"),
            "archive_bytes": (payload / "cache.tar.zst").stat().st_size,
            "build": report,
        },
    )
    benchmark.canaries["seed-build-and-cache-archive"] = True


def compare(benchmark, payload, original, first):
    started = time.perf_counter()
    manifest = validate_payload(payload, identity())
    benchmark.records.append(
        {"name": "validate-payload", "seconds": round(time.perf_counter() - started, 3)}
    )
    for name in INPUTS:
        shutil.copy2(payload / "inputs" / name, FRONTEND / name)
    prepare(benchmark, frozen=True)
    source = FRONTEND / "src/lib/keyboard.ts"
    needle = b"const IME_KEYCODE = 229;"
    assert original["src/lib/keyboard.ts"].count(needle) == 1
    edited = original["src/lib/keyboard.ts"].replace(
        needle, f'const IME_KEYCODE = (console.info("{MARKER}"), 229);'.encode()
    )
    order = [first, "transported" if first == "cold" else "cold"]
    routes = [manifest["build"]["routes"]]
    for case in order:
        reset_output(FRONTEND, keep_cache=False)
        if case == "transported":
            started = time.perf_counter()
            restore_cache(payload)
            benchmark.records.append(
                {
                    "name": "restore-cache",
                    "seconds": round(time.perf_counter() - started, 3),
                }
            )
        source.write_bytes(edited)
        report = build(benchmark, f"{case}-edited-build", edited=True)
        routes.append(report["routes"])
        if case == "transported":
            reset_output(FRONTEND, keep_cache=True)
            source.write_bytes(original["src/lib/keyboard.ts"])
            report = build(benchmark, "transported-restored-build", edited=False)
            routes.append(report["routes"])
    benchmark.canaries["all-routes-retained-after-transfer-and-source-edits"] = len(
        routes
    ) == 4 and all(route == routes[0] for route in routes)
    shutil.copy2(payload / "manifest.json", benchmark.output / "seed-manifest.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("seed", "compare"), required=True)
    parser.add_argument("--first", choices=("cold", "transported"), default="cold")
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark = Benchmark(args.output, mode="builds")
    original = {
        name: (FRONTEND / name).read_bytes() if (FRONTEND / name).exists() else None
        for name in (*INPUTS, "src/lib/keyboard.ts")
    }
    try:
        if args.mode == "seed":
            seed(benchmark, args.payload.resolve(), original)
        else:
            compare(benchmark, args.payload.resolve(), original, args.first)
        if not benchmark.canaries or not all(benchmark.canaries.values()):
            raise RuntimeError("Cache transport compatibility checks failed")
    finally:
        restore_inputs(original)
        write_json(benchmark.output / "measurements.json", benchmark.records)
        write_json(benchmark.output / "summary.json", benchmark.canaries)


if __name__ == "__main__":
    main()
