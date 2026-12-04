#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
backend_dir="$PWD"
python3 -c 'import sys; assert (3, 11) <= sys.version_info[:2] < (3, 14), sys.version'
# Match the lockfile writer while installing into compile_python_fuzzer's interpreter.
python3 -m venv "$WORK/poetry"
"$WORK/poetry/bin/pip" install --no-cache-dir poetry==2.5.1
builder_prefix=$(python3 -c 'import sys; print(sys.prefix)')
VIRTUAL_ENV="$builder_prefix" "$WORK/poetry/bin/poetry" install --only main --no-interaction
export PYTHONPATH="$backend_dir:$backend_dir/../autogpt_libs${PYTHONPATH:+:$PYTHONPATH}"
prisma generate --schema schema.prisma

for script in "$backend_dir"/fuzz/fuzz_*.py; do
    target=$(basename "$script" .py)
    name=${target#fuzz_}
    compile_python_fuzzer "$script" --hidden-import=atheris --copy-metadata=prisma
    (cd "fuzz/seeds/$name" && zip -q -j "$OUT/${target}_seed_corpus.zip" ./*.bin)
    cp "fuzz/dicts/$name.dict" "$OUT/$target.dict"
done
