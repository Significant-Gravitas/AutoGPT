#!/bin/bash
# Builds the harnesses for OSS-Fuzz in its base-builder-python image, whose
# python3 compile_python_fuzzer bundles each harness with.
set -euo pipefail
shopt -s nullglob

cd "$(dirname "$0")/.."
backend_dir="$PWD"
python3 -c 'import sys; assert (3, 11) <= sys.version_info[:2] < (3, 14), sys.version'
# Install the locked dependencies into that python3, with uv from a venv of its
# own. Keep its version the same as in .github/actions/platform-python-setup.
python3 -m venv "$WORK/uv"
"$WORK/uv/bin/pip" install --no-cache-dir "uv==0.13.15"
export UV_HTTP_RETRIES=8
"$WORK/uv/bin/uv" export --quiet --locked --no-dev --no-emit-project --output-file "$WORK/requirements.txt"
"$WORK/uv/bin/uv" pip install --system --python "$(command -v python3)" --requirements "$WORK/requirements.txt"
export PYTHONPATH="$backend_dir:$backend_dir/../autogpt_libs${PYTHONPATH:+:$PYTHONPATH}"

# backend.util.json, and the targets that import it, need the generated
# client. Fetch the Prisma CLI first, retrying its download as CI does.
for attempt in 1 2 3; do
    prisma --version && break
    [ "$attempt" -lt 3 ] || exit 1
    sleep $((attempt * 15))
done
prisma generate --schema schema.prisma

for script in "$backend_dir"/fuzz/fuzz_*.py; do
    target=$(basename "$script" .py)
    name=${target#fuzz_}
    # Atheris is imported by name, and pydantic and opentelemetry-sdk read
    # these distributions' versions when the targets are imported.
    compile_python_fuzzer "$script" --hidden-import=atheris \
        --copy-metadata=email-validator --copy-metadata=opentelemetry-sdk
    # The regression inputs seed each target too, so every session replays them.
    zip -q -j "$OUT/${target}_seed_corpus.zip" \
        "fuzz/seeds/$name"/*.bin "fuzz/regressions/$name"/*.bin
    cp "fuzz/dicts/$name.dict" "$OUT/$target.dict"
done
