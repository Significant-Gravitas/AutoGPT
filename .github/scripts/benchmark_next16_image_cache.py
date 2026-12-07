import argparse
import hashlib
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "autogpt_platform/frontend"
MARKER = "ci_next16_image_cache_invalidation"
BUILD_ARGS = {
    "NEXT_PUBLIC_PW_TEST": "true",
    "NEXT_PUBLIC_SOURCEMAPS": "true",
    "NEXT_SKIP_BUILD_CHECKS": "true",
}
IMAGE_REPORT = r"""
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
assert(fs.existsSync('/app/server.js'));
function files(directory) {
  return fs.readdirSync(directory, {withFileTypes: true}).flatMap(entry => {
    const name = path.join(directory, entry.name);
    return entry.isDirectory() ? files(name) : [name];
  });
}
const staticFiles = files('/app/.next/static');
const maps = staticFiles.filter(name => name.endsWith('.js.map'));
assert(maps.length > 0);
const routes = {};
for (const kind of ['app-paths', 'pages']) {
  routes[kind] = Object.keys(JSON.parse(fs.readFileSync(`/app/.next/server/${kind}-manifest.json`))).sort();
}
assert(routes['app-paths'].length >= 90);
const marker = staticFiles.some(name => name.endsWith('.js') && fs.readFileSync(name, 'utf8').includes(process.env.CACHE_PROBE_MARKER));
console.log(JSON.stringify({routes, browser_source_maps: maps.length, marker}));
"""


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity():
    return {
        "source_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "build_args": BUILD_ARGS,
        "dockerfile_sha256": digest(FRONTEND / "Dockerfile"),
        "lock_sha256": digest(FRONTEND / "pnpm-lock.yaml"),
        "platform": "linux/amd64",
    }


def validate_members(members):
    for member in members:
        path = PurePosixPath(member.name)
        if (
            path.is_absolute()
            or not path.parts
            or path.parts[0] != "cache"
            or ".." in path.parts
            or "\\" in member.name
            or not (member.isfile() or member.isdir())
        ):
            raise ValueError(f"Unexpected compiler cache member: {member.name}")


class Probe:
    def __init__(self, output):
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.records = []
        self.builders = []
        self.images = []

    def run(self, name, command):
        started = time.monotonic()
        with (self.output / f"{name}.log").open("w") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=log)
        self.records.append(
            {
                "name": name,
                "seconds": time.monotonic() - started,
                "exit_code": result.returncode,
            }
        )
        if result.returncode:
            raise RuntimeError(f"{name} failed; see its retained log")

    def builder(self, label):
        name = f"next16-probe-{os.environ['GITHUB_RUN_ID']}-{label}"
        self.run(
            f"{label}-builder",
            [
                "docker",
                "buildx",
                "create",
                "--name",
                name,
                "--driver",
                "docker-container",
                "--bootstrap",
            ],
        )
        self.builders.append(name)
        return name

    def build(
        self, label, builder, dockerfile, *, seed=None, target="prod", output=None
    ):
        command = [
            "docker",
            "buildx",
            "build",
            "--builder",
            builder,
            "--progress",
            "plain",
            "--platform",
            "linux/amd64",
            "--file",
            str(dockerfile),
            "--target",
            target,
        ]
        for key, value in BUILD_ARGS.items():
            command.extend(["--build-arg", f"{key}={value}"])
        if seed:
            command.extend(["--build-context", f"compiler-cache={seed}"])
        image = f"autogpt-next16-cache-probe:{os.environ['GITHUB_RUN_ID']}-{label}"
        if output:
            command.extend(["--output", f"type=local,dest={output}"])
        else:
            command.extend(["--load", "--tag", image])
            self.images.append(image)
        self.run(f"{label}-image", [*command, str(ROOT)])
        return image

    def report(self, label, image, expected_marker):
        report = json.loads(
            subprocess.check_output(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--entrypoint",
                    "node",
                    "-e",
                    f"CACHE_PROBE_MARKER={MARKER}",
                    image,
                    "-e",
                    IMAGE_REPORT,
                ],
                text=True,
            )
        )
        if report["marker"] != expected_marker:
            raise ValueError(f"Stale source in {label}: {report}")
        (self.output / f"{label}-inventory.json").write_text(
            json.dumps(report, indent=2)
        )
        return report

    def close(self, error):
        (self.output / "measurements.json").write_text(
            json.dumps(
                {
                    "identity": identity(),
                    "records": self.records,
                    "error": error,
                },
                indent=2,
            )
        )
        for builder in self.builders:
            subprocess.run(["docker", "buildx", "rm", builder], check=False)
        for image in self.images:
            subprocess.run(["docker", "image", "rm", image], check=False)


def seed_cache(probe, archive_dir):
    archive_dir.mkdir(parents=True, exist_ok=True)
    dockerfile = probe.output / "seed.Dockerfile"
    dockerfile.write_text(
        (FRONTEND / "Dockerfile").read_text()
        + "\nFROM scratch AS cache-export\nCOPY --from=build /app/.next/cache /cache\n"
    )
    builder = probe.builder("seed")
    probe.build(
        "seed", builder, dockerfile, target="cache-export", output=probe.output / "raw"
    )
    image = probe.build("seed-validation", builder, dockerfile)
    report = probe.report("seed", image, False)
    archive = archive_dir / "compiler-cache.tar.zst"
    probe.run(
        "pack-cache",
        [
            "tar",
            "--use-compress-program=zstd",
            "-cf",
            str(archive),
            "-C",
            str(probe.output / "raw"),
            "cache",
        ],
    )
    manifest = {
        "identity": identity(),
        "archive_sha256": digest(archive),
        "archive_bytes": archive.stat().st_size,
        "routes": report["routes"],
    }
    (archive_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (probe.output / "seed-manifest.json").write_text(json.dumps(manifest, indent=2))


def consume_cache(probe, archive_dir, first):
    manifest = json.loads((archive_dir / "manifest.json").read_text())
    archive = archive_dir / "compiler-cache.tar.zst"
    started = time.monotonic()
    if manifest["identity"] != identity() or manifest["archive_sha256"] != digest(
        archive
    ):
        raise ValueError("Compiler cache identity or integrity mismatch")
    raw_tar = probe.output / "cache.tar"
    probe.run("decompress-cache", ["zstd", "-d", str(archive), "-o", str(raw_tar)])
    extracted = probe.output / "extracted"
    extracted.mkdir()
    with tarfile.open(raw_tar) as contents:
        validate_members(contents.getmembers())
        contents.extractall(extracted, filter="data")
    raw_tar.unlink()
    probe.records.append(
        {
            "name": "validate-and-extract-cache",
            "seconds": time.monotonic() - started,
            "exit_code": 0,
        }
    )
    original_dockerfile = (FRONTEND / "Dockerfile").read_text()
    needle = "    pnpm run copy:vad-assets \\\n"
    assert original_dockerfile.count(needle) == 1
    transported_dockerfile = original_dockerfile.replace(
        needle,
        "    --mount=type=bind,from=compiler-cache,target=/compiler-cache \\\n    mkdir -p .next && cp -a /compiler-cache/cache .next/cache \\\n    && pnpm run copy:vad-assets \\\n",
    )
    candidate = probe.output / "transported.Dockerfile"
    candidate.write_text(transported_dockerfile)
    source = FRONTEND / "src/lib/keyboard.ts"
    original_source = source.read_bytes()
    source_needle = b"const IME_KEYCODE = 229;"
    assert original_source.count(source_needle) == 1
    inventories = []
    try:
        source.write_bytes(
            original_source.replace(
                source_needle,
                f'const IME_KEYCODE = (console.info("{MARKER}"), 229);'.encode(),
            )
        )
        for label in [first, "transported" if first == "cold" else "cold"]:
            builder = probe.builder(label)
            image = probe.build(
                label,
                builder,
                candidate if label == "transported" else FRONTEND / "Dockerfile",
                seed=extracted if label == "transported" else None,
            )
            inventories.append(probe.report(label, image, True)["routes"])
            if label == "transported":
                source.write_bytes(original_source)
                restored = probe.build("restored", builder, candidate, seed=extracted)
                inventories.append(probe.report("restored", restored, False)["routes"])
                source.write_bytes(
                    original_source.replace(
                        source_needle,
                        f'const IME_KEYCODE = (console.info("{MARKER}"), 229);'.encode(),
                    )
                )
        if len(inventories) != 3 or any(
            routes != manifest["routes"] for routes in inventories
        ):
            raise ValueError("Built image route inventories differ")
    finally:
        source.write_bytes(original_source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["seed", "consume"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--first", choices=["cold", "transported"], default="cold")
    args = parser.parse_args()
    probe = Probe(args.output)
    error = None
    try:
        if args.mode == "seed":
            seed_cache(probe, args.archive)
        else:
            consume_cache(probe, args.archive, args.first)
    except Exception as failure:
        error = str(failure)
        raise
    finally:
        probe.close(error)


if __name__ == "__main__":
    main()
