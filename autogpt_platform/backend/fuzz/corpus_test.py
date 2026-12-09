"""Each harness passes on its seeds and regression inputs, with the network
off, and has a dictionary libFuzzer can read."""

import re
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

from backend.executor.input_depth import MAX_STORED_JSON_DEPTH
from fuzz import fuzz_json_util, fuzz_truncate
from fuzz.network import offline

ROOT = Path(__file__).parent
HARNESSES = sorted(path.stem.removeprefix("fuzz_") for path in ROOT.glob("fuzz_*.py"))
# An optional name, then a quoted value of printable ASCII other than " and \,
# or the escapes \\, \" and \xNN, as libFuzzer's ParseDictionaryFile reads one.
# A backslash can only start an escape, so the match never backtracks.
DICTIONARY_ENTRY = re.compile(
    r'(?:\w+\s*=\s*)?"(?:[\x20\x21\x23-\x5b\x5d-\x7e]|\\(?:[\\"]|x[0-9A-Fa-f]{2}))+"'
)
# Git for Windows refuses to check out a path with a device name, whatever its
# extension, or with one of these characters.
WINDOWS_DEVICE_NAME = re.compile(r"(?:con|prn|aux|nul|com\d|lpt\d)(?:\..*)?", re.I)
WINDOWS_FORBIDDEN = set('<>:"|?*\\')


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


@pytest.mark.parametrize("harness", [fuzz_json_util, fuzz_truncate])
def test_harness_depth_matches_the_executor(harness: ModuleType) -> None:
    assert harness.MAX_STORED_JSON_DEPTH == MAX_STORED_JSON_DEPTH


def test_input_names_check_out_on_every_platform() -> None:
    paths = [path.relative_to(ROOT) for path in ROOT.rglob("*")]
    for path in paths:
        for part in path.parts:
            assert not WINDOWS_DEVICE_NAME.fullmatch(part), path
            assert not WINDOWS_FORBIDDEN & set(part), path
    folded = [str(path).casefold() for path in paths]
    assert len(folded) == len(set(folded)), "two input names differ only by case"
