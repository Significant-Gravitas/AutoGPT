"""The block under "A minimal block" in docs/platform/new_blocks.md must work.

Contributors copy that block, and the docs site only displays it, so nothing
else would notice the block API changing under it. This test pastes in a real
ID, as the page tells readers to, and puts the block through the checks every
block in the repository passes: the loader's, and those in test_block.py.

It does that in a child process. get_blocks() loads every subclass of Block in
the process, so a block defined in this one would turn up in the block list of
every later test.
"""

import importlib.util
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[3]
GUIDE = BACKEND_DIR.parents[1] / "docs" / "platform" / "new_blocks.md"
BLOCK_TESTS = Path(__file__).with_name("test_block.py")
PLACEHOLDER_ID = "paste-a-uuid-you-generated-once"
GUIDE_BLOCK_MODULE = "guide_minimal_block"


def _guide_block_source() -> str:
    page = GUIDE.read_text(encoding="utf-8")
    _, heading, section = page.partition("\n## A minimal block\n")
    assert heading, f'{GUIDE} has no "## A minimal block" section.'
    fence = re.search(r"```python\n(.*?)\n```", section, re.S)
    # The block has to sit in this section, so no heading may come before its
    # fence. Only the text before the fence counts: "## " in the code is a comment.
    assert (
        fence and "\n## " not in section[: fence.start()]
    ), f'"A minimal block" in {GUIDE} has no python code block.'
    return fence.group(1)


def test_the_guides_minimal_block_passes_every_block_check(tmp_path: Path):
    source = _guide_block_source()
    # Readers copy the block as it stands, so a real ID would be in every copy.
    assert PLACEHOLDER_ID in source, f'Keep id="{PLACEHOLDER_ID}" in {GUIDE}.'
    block_file = tmp_path / f"{GUIDE_BLOCK_MODULE}.py"
    block_file.write_text(
        source.replace(PLACEHOLDER_ID, str(uuid.uuid4())), encoding="utf-8"
    )
    this_module = ".".join(
        Path(__file__).resolve().relative_to(BACKEND_DIR).with_suffix("").parts
    )

    child = subprocess.run(
        [sys.executable, "-m", this_module, str(block_file)],
        cwd=BACKEND_DIR,
        # A failing block test's log has emoji in it; read it as UTF-8 anywhere.
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )

    assert child.returncode == 0, (
        f"The minimal block in {GUIDE} fails the block checks:\n"
        f"{child.stdout[-6000:]}\n{child.stderr[-6000:]}"
    )


def _check_block_file(block_file: str) -> int:  # pragma: no cover - child process
    """Load the block, then run test_block.py's per-block tests on it alone."""
    import pytest

    from backend.blocks import get_blocks
    from backend.blocks._base import Block

    spec = importlib.util.spec_from_file_location(GUIDE_BLOCK_MODULE, block_file)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[GUIDE_BLOCK_MODULE] = module
    spec.loader.exec_module(module)
    blocks = [
        value
        for value in vars(module).values()
        if isinstance(value, type)
        and issubclass(value, Block)
        and value.__module__ == GUIDE_BLOCK_MODULE
    ]
    if len(blocks) != 1:
        print(f"Expected one block class in the example, found {blocks}.")
        return 1
    [block] = blocks

    # The loader raises on a block that breaks one of its rules, and leaves
    # out a block whose provider isn't configured.
    if block not in get_blocks().values():
        print(f"The loader left {block.__name__} out.")
        return 1
    # execute_block_test passes a block with no test data without running it.
    instance = block()
    if not instance.test_input or not instance.test_output:
        print(f"{block.__name__} needs test_input and test_output.")
        return 1

    outcomes: dict[str, str] = {}

    class OnlyThisBlock:
        def pytest_collection_modifyitems(self, config, items):
            ours = [
                item
                for item in items
                if getattr(item, "callspec", None) is not None
                and item.callspec.params.get("block") is block
            ]
            config.hook.pytest_deselected(
                items=[item for item in items if item not in ours]
            )
            items[:] = ours

        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.outcome != "passed":
                outcomes[report.nodeid] = report.outcome

    exit_code = pytest.main(
        [str(BLOCK_TESTS), "-p", "no:cacheprovider", "-q"],
        plugins=[OnlyThisBlock()],
    )
    not_passed = {
        test: outcome for test, outcome in outcomes.items() if outcome != "passed"
    }
    if exit_code != 0 or not_passed:
        print(f"pytest exit code {exit_code}; not passed: {not_passed}")
        return 1
    print(f"{block.__name__} passed {len(outcomes)} block tests: {sorted(outcomes)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - the child process
    sys.exit(_check_block_file(sys.argv[1]))
