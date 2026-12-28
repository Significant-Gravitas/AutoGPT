import pytest

from scripts.dead_code import Finding, compare

FOUND_PATH = "backend/backend/new_pkg/adapter.py"


@pytest.mark.parametrize(
    "listed_path, expect_new",
    [
        # The listed definition is the one found.
        (FOUND_PATH, False),
        # The listed one was deleted or put to use, and its file is still there.
        ("backend/scripts/dead_code.py", True),
        # Its file is gone, and a file of the same name elsewhere has one too.
        ("backend/backend/old_pkg/adapter.py", True),
        # Its file is gone, and the definition turned up in a file of another name.
        ("backend/backend/old_pkg/client.py", True),
    ],
)
def test_a_listed_definition_covers_only_itself(listed_path: str, expect_new: bool):
    finding = Finding(path=FOUND_PATH, typ="method", name="send_ephemeral", line=3)

    new, _ = compare([finding], [f"{listed_path}: method send_ephemeral"])

    assert new == ([finding] if expect_new else [])
