import pytest

from scripts.dead_code import Finding, compare

# A path that exists, relative to autogpt_platform/, so its baseline entries never read as moved.
LIVE_FILE = "backend/scripts/dead_code.py"


@pytest.mark.parametrize(
    "listed_path, found_path, expect_moved",
    [
        # The listed definition was deleted or put to use, and its file is still there.
        (LIVE_FILE, "backend/backend/other/adapter.py", False),
        # Its file is gone and one of the same name holds the definition: a move.
        (
            "backend/backend/old_pkg/adapter.py",
            "backend/backend/new_pkg/adapter.py",
            True,
        ),
        # Its file is gone, but the definition turned up in an unrelated file.
        (
            "backend/backend/old_pkg/adapter.py",
            "backend/backend/new_pkg/client.py",
            False,
        ),
    ],
)
def test_a_listed_name_exempts_a_new_definition_only_when_it_moved(
    listed_path: str, found_path: str, expect_moved: bool
):
    finding = Finding(path=found_path, typ="method", name="send_ephemeral", line=3)

    new, moved, stale = compare([finding], [f"{listed_path}: method send_ephemeral"])

    assert (moved, new) == (([finding], []) if expect_moved else ([], [finding]))
    assert stale == [f"{listed_path}: method send_ephemeral"]
