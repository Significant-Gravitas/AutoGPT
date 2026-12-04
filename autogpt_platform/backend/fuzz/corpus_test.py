"""Each harness passes on its seeds and regression inputs, with the network
off, and has a dictionary libFuzzer can read."""

import re
from importlib import import_module
from pathlib import Path

import pytest

from backend.executor.input_depth import MAX_STORED_JSON_DEPTH
from fuzz import fuzz_json_util
from fuzz.network import offline

ROOT = Path(__file__).parent
HARNESSES = sorted(path.stem.removeprefix("fuzz_") for path in ROOT.glob("fuzz_*.py"))
# An optional name, then a quoted value of printable ASCII and \\, \" or \xNN
# escapes, as libFuzzer's ParseDictionaryFile reads one.
DICTIONARY_ENTRY = re.compile(
    r'(?:\w+\s*=\s*)?"(?:[ !#-\[\]-~]|\\[\\"]|\\x[0-9A-Fa-f]{2})+"'
)


@pytest.mark.parametrize("name", HARNESSES)
def test_harness_passes_on_its_inputs(name: str) -> None:
    seeds = sorted((ROOT / "seeds" / name).glob("*.bin"))
    assert seeds, f"No seeds for {name}"
    regressions = sorted((ROOT / "regressions" / name).glob("*.bin"))
    with offline():
        harness = import_module(f"fuzz.fuzz_{name}")
        for path in [*seeds, *regressions]:
            try:
                harness.test_one_input(path.read_bytes())
            except Exception as exc:
                exc.add_note(f"Input: fuzz/{path.relative_to(ROOT)}")
                raise


@pytest.mark.parametrize("name", HARNESSES)
def test_harness_dictionary_parses(name: str) -> None:
    lines = (ROOT / "dicts" / f"{name}.dict").read_text().splitlines()
    entries = [line.strip() for line in lines if not line.strip().startswith("#")]
    assert [entry for entry in entries if entry]
    for entry in filter(None, entries):
        assert DICTIONARY_ENTRY.fullmatch(entry), entry


def test_inputs_and_dictionaries_belong_to_harnesses() -> None:
    for folder in ("seeds", "regressions"):
        assert {path.name for path in (ROOT / folder).iterdir()} <= set(HARNESSES)
    assert sorted(path.stem for path in (ROOT / "dicts").glob("*.dict")) == HARNESSES


def test_json_util_stops_at_the_depth_the_executor_stores() -> None:
    assert fuzz_json_util.MAX_STORED_JSON_DEPTH == MAX_STORED_JSON_DEPTH
