"""Every ShipStation block's own test inputs, and what the blocks declare."""

import runpy
from pathlib import Path

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks._person import PersonUse
from backend.blocks.shipstation import (
    buy_label,
    fulfillments,
    inventory,
    labels,
    rates,
    shipments,
    tracking,
    void_label,
)
from backend.sdk.registry import AutoRegistry
from backend.util.test import execute_block_test

MODULES = (
    buy_label,
    fulfillments,
    inventory,
    labels,
    rates,
    shipments,
    tracking,
    void_label,
)
BLOCKS = [
    cls
    for module in MODULES
    for cls in vars(module).values()
    if isinstance(cls, type)
    and issubclass(cls, Block)
    and cls.__module__ == module.__name__
]


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
async def test_block_runs_its_own_test(block: type[Block]):
    await execute_block_test(block())


def test_every_block_is_named_as_people_read_it():
    assert sorted(cls().display_name for cls in BLOCKS) == [
        "Buy ShipStation Label",
        "Compare ShipStation Rates",
        "Estimate ShipStation Rates",
        "List ShipStation Fulfillments",
        "List ShipStation Inventory",
        "List ShipStation Labels",
        "List ShipStation Shipments",
        "Track ShipStation Package",
        "Void ShipStation Label",
    ]


def test_only_buying_and_voiding_change_anything():
    changes = {"ShipStationBuyLabelBlock", "ShipStationVoidLabelBlock"}
    assert {cls.__name__: cls().effect for cls in BLOCKS} == {
        cls.__name__: (
            BlockEffect.EXTERNAL if cls.__name__ in changes else BlockEffect.READ
        )
        for cls in BLOCKS
    }


def test_a_teams_expert_can_use_every_block():
    assert {cls.__name__: cls.person_use for cls in BLOCKS} == {
        cls.__name__: (
            PersonUse.NOTHING_OF_THEIRS
            if cls.__name__ == "ShipStationBuyLabelBlock"
            else PersonUse.CANT_TELL
        )
        for cls in BLOCKS
    }


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
def test_the_key_help_says_what_a_shop_owner_must_know(block: type[Block]):
    field = block().input_schema.jsonschema()["properties"]["credentials"]
    for fact in (
        "Standard or Premium",
        "only the account owner",
        "expires",
        "one active V2 key",
        "cut off another tool",
    ):
        assert fact in field["description"]


def test_a_server_key_never_becomes_a_shared_credential(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("SHIPSTATION_API_KEY", "server-key-must-not-be-shared")
    monkeypatch.setattr(AutoRegistry, "_providers", {})
    monkeypatch.setattr(AutoRegistry, "_default_credentials", [])
    monkeypatch.setattr(AutoRegistry, "_api_key_mappings", {})

    runpy.run_path(str(Path(__file__).with_name("_config.py")))

    provider = AutoRegistry.get_provider("shipstation")
    assert provider is not None
    assert provider.supported_auth_types == {"api_key"}
    assert AutoRegistry.get_all_credentials() == []
