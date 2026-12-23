import ast

from backend.blocks import load_every_block
from backend.blocks._person import _imported, _is_platform, knows_the_person
from backend.util.architecture_test import BACKEND_ROOT, _parsed

# ---------------------------------------------------------------------------
# Rule: a block that can tell whose run it is says what it does with that
# ---------------------------------------------------------------------------
#
# Motivation: a block is handed the id of the person it runs for, so it can use
# what is kept under that id with no connection between them. An expert a team
# owns never works with what is one member's own, so it is refused a block that
# does, and one that doesn't say (`backend/blocks/_person.py`).


def test_a_block_that_knows_the_person_says_what_it_does_with_them():
    every = load_every_block().values()
    knowing = {block for block in every if knows_the_person(block)}
    # Those that do today; a scan that sees none proves nothing.
    assert {"AIConversationBlock", "ListLibraryAgentsBlock"} <= {
        block.__name__ for block in knowing
    }
    silent = sorted(block.__name__ for block in knowing if block.person_use is None)
    assert not silent, (
        "These blocks can tell whose run it is: `run` takes an id of the "
        "person's, or the block's file, or one it imports, reads it from the "
        "run's context or imports a part of the platform. Give each a "
        "`person_use`:\n"
        "- PersonUse.THEIR_ACCOUNT when it reads or changes something of the "
        "person's own that no connection guards, such as their library, inbox or "
        "saved data;\n"
        "- PersonUse.NOTHING_OF_THEIRS when it doesn't, with the reason if that "
        "isn't plain.\n\n  " + "\n  ".join(silent)
    )


def test_a_block_with_nothing_to_say_says_nothing():
    needless = sorted(
        block.__name__
        for block in load_every_block().values()
        if block.person_use is not None and not knows_the_person(block)
    )
    assert not needless, (
        "These blocks can't tell whose run it is, so their `person_use` says "
        "nothing. Take it away:\n  " + "\n  ".join(needless)
    )


def test_the_sdk_gives_a_block_no_other_way_to_the_platform():
    """The scan above doesn't look through `backend.sdk`, which most blocks
    import, so what that takes from the platform is listed here."""
    sdk = BACKEND_ROOT / "sdk/__init__.py"
    taken = {
        name
        for node in ast.walk(_parsed(sdk))
        for module, name in _imported(node, sdk)
        if _is_platform(module, name)
    }
    # Prices, and a webhook's own settings by its id.
    assert taken == {
        "BlockCost",
        "BlockCostType",
        "UsageTransactionMetadata",
        "block_usage_cost",
        "update_webhook",
    }, (
        "A block could reach something of the person's through `backend.sdk` "
        "unseen. Import it from its own module instead (`backend/blocks/_person.py`)."
    )
