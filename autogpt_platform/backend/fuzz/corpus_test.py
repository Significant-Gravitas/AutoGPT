from importlib import import_module
from pathlib import Path

import pytest

from fuzz.network import offline

ROOT = Path(__file__).parent


@pytest.mark.parametrize(
    "script", sorted(ROOT.glob("fuzz_*.py")), ids=lambda path: path.stem
)
def test_corpus(script: Path) -> None:
    name = script.stem.removeprefix("fuzz_")
    seeds = sorted((ROOT / "seeds" / name).glob("*.bin"))
    assert seeds, f"No seeds for {name}"
    with offline():
        harness = import_module(f"fuzz.{script.stem}")
        for path in [*seeds, *sorted((ROOT / "regressions" / name).glob("*.bin"))]:
            try:
                harness.test_one_input(path.read_bytes())
            except Exception as exc:
                exc.add_note(str(path.relative_to(ROOT)))
                raise
