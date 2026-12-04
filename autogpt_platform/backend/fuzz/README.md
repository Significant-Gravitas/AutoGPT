# Backend fuzz harnesses

OSS-Fuzz builds from the AutoGPT `dev` branch. Its project wrapper runs
`fuzz/build.sh` inside the Python builder.

To run a harness locally, use a backend development environment with the
locked dependencies, generated Prisma client and Atheris installed. From
`autogpt_platform/backend`, give libFuzzer a writable copy of the seeds:

```sh
corpus=$(mktemp -d)
cp fuzz/seeds/file_parse/*.bin "$corpus/"
PYTHONPATH="$PWD:$PWD/../autogpt_libs" python -m fuzz.fuzz_file_parse \
    -max_total_time=300 -dict=fuzz/dicts/file_parse.dict "$corpus"
```

To add a target, create `fuzz_<name>.py` with a `test_one_input(data: bytes)`
callback. In `main()`, instrument the target imports with Atheris inside
the network tripwire. Let unexpected exceptions escape. Add representative
inputs under `seeds/<name>/*.bin` and a libFuzzer dictionary at
`dicts/<name>.dict`. The builder and `fuzz/corpus_test.py` discover these
scripts by filename. The pytest also reads `regressions/<name>/*.bin`.
