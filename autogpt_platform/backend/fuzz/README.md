# Backend fuzz harnesses

Atheris harnesses for the backend code that parses or checks what users
send. OSS-Fuzz builds them from the AutoGPT `dev` branch: its project wrapper
runs `fuzz/build.sh` inside the Python builder image.

| Harness | Target |
| --- | --- |
| `fuzz_dynamic_fields.py` | Dynamic pin paths (`_$_`, `_#_`, `_@_`) |
| `fuzz_file_parse.py` | `parse_file_content` for each text format |
| `fuzz_filename.py` | `sanitize_filename` |
| `fuzz_json_util.py` | `SafeJson`, `sanitize_json` and `nesting_depth` |
| `fuzz_regex.py` | `compile_user_regex` |
| `fuzz_text_format.py` | The template sandbox's format and repeat caps |
| `fuzz_truncate.py` | `truncate`, the size cap on published and shown values |
| `fuzz_type_convert.py` | `convert`, the block input coercion |
| `fuzz_url.py` | The SSRF guard in `Requests`, through aiohttp |
| `fuzz_url_redaction.py` | Credential masking in logged URLs |
| `fuzz_xml.py` | `XMLParserBlock` |
| `fuzz_yaml.py` | `load_bounded_yaml` |
| `fuzz_zip.py` | The capped readers in `zip_member` |

Each harness's docstring states the properties it checks and how it reads
its input. A harness raises only when its target breaks one of them. It never
touches the network: `network.py` replaces the socket API with a tripwire
while target code runs.

## Running one

Use a backend development environment with the locked dependencies, the
generated Prisma client and Atheris installed. From `autogpt_platform/backend`,
give libFuzzer a writable copy of the seeds:

```sh
corpus=$(mktemp -d)
cp fuzz/seeds/file_parse/*.bin fuzz/regressions/file_parse/*.bin "$corpus/"
PYTHONPATH="$PWD:$PWD/../autogpt_libs" python -m fuzz.fuzz_file_parse \
    -max_total_time=300 -dict=fuzz/dicts/file_parse.dict "$corpus"
```

To replay one input, pass its file instead of a folder.

## Adding a harness

Create `fuzz_<name>.py`. Import the target inside
`with target_imports(__name__, ...)`, naming the packages to instrument, then
define `test_one_input(data: bytes)`. Catch the errors the target documents,
raise `AssertionError` when a property breaks, and let anything else escape.
End with `if __name__ == "__main__": fuzz(test_one_input)`. CI imports the
module without Atheris, so import Atheris nowhere else.

Add a few representative inputs as `seeds/<name>/*.bin` and a libFuzzer
dictionary as `dicts/<name>.dict`. The builder and `corpus_test.py` find
harnesses by filename.

When a fix lands for something a harness found, add the input that found it
as `regressions/<name>/<sha1 prefix>.bin`. CI replays every seed and
regression input through its harness, and the builder adds them to the
harness's seed corpus. The `.bin` files are binary to Git, so their bytes are
committed exactly as written.
