import argparse
import json
import subprocess
import tarfile
import time
from pathlib import Path

from benchmark_next16_image_cache import FRONTEND, digest, identity, validate_members

SEED_SHA = "e5c6f8f739f9edba864ecc656bd2e56b4ebc093a"


def prepare(archive_dir: Path, output: Path) -> None:
    started = time.monotonic()
    manifest = json.loads((archive_dir / "manifest.json").read_text())
    expected = {**identity(), "source_sha": SEED_SHA}
    archive = archive_dir / "compiler-cache.tar.zst"
    if (
        manifest["identity"] != expected
        or digest(archive) != manifest["archive_sha256"]
    ):
        raise ValueError("Compiler cache identity or integrity mismatch")
    output.mkdir(parents=True, exist_ok=True)
    raw_tar = output / "cache.tar"
    subprocess.run(["zstd", "-d", str(archive), "-o", str(raw_tar)], check=True)
    extracted = output / "extracted"
    extracted.mkdir()
    with tarfile.open(raw_tar) as contents:
        validate_members(contents.getmembers())
        contents.extractall(extracted, filter="data")
    raw_tar.unlink()
    original = (FRONTEND / "Dockerfile").read_text()
    needle = "    pnpm run copy:vad-assets \\\n"
    if original.count(needle) != 1:
        raise ValueError("Unexpected frontend build command")
    candidate = original.replace(
        needle,
        "    --mount=type=bind,from=compiler-cache,target=/compiler-cache \\\n"
        "    mkdir -p .next && cp -a /compiler-cache/cache .next/cache \\\n"
        "    && pnpm run copy:vad-assets \\\n",
    )
    dockerfile = output / "frontend.Dockerfile"
    dockerfile.write_text(candidate)
    overrides = {
        "target": {
            "frontend": {
                "dockerfile": str(dockerfile),
                "contexts": {"compiler-cache": str(extracted)},
            }
        }
    }
    (output / "bake.json").write_text(json.dumps(overrides))
    (output / "prepared.json").write_text(
        json.dumps(
            {
                "seed_identity": manifest["identity"],
                "consumer_identity": identity(),
                "prepare_seconds": time.monotonic() - started,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.output)
