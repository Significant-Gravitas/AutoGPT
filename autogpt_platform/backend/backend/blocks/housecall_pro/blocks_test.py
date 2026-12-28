import re
import runpy
from pathlib import Path

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks.housecall_pro import customers, estimates, invoices, jobs, leads
from backend.sdk.registry import AutoRegistry
from backend.util.test import execute_block_test

BLOCKS = [
    cls
    for module in (customers, estimates, invoices, jobs, leads)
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
        "Create Housecall Pro Customer",
        "Create Housecall Pro Job",
        "Create Housecall Pro Lead",
        "Find Housecall Pro Customers",
        "List Housecall Pro Estimates",
        "List Housecall Pro Invoices",
        "List Housecall Pro Jobs",
        "Reschedule Housecall Pro Job",
    ]


def test_blocks_that_can_message_a_customer_say_so():
    effects = {
        "HousecallProCreateCustomerBlock": BlockEffect.EXTERNAL_JUDGED,
        "HousecallProCreateLeadBlock": BlockEffect.EXTERNAL,
        "HousecallProCreateJobBlock": BlockEffect.EXTERNAL,
        "HousecallProRescheduleJobBlock": BlockEffect.EXTERNAL,
    }
    assert {cls.__name__: cls().effect for cls in BLOCKS} == {
        cls.__name__: effects.get(cls.__name__, BlockEffect.READ) for cls in BLOCKS
    }
    for cls in BLOCKS:
        if effects.get(cls.__name__) == BlockEffect.EXTERNAL:
            assert re.search("may text (and email )?the customer", cls().description)


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
def test_the_key_field_names_the_plan_and_the_kind_of_key(block: type[Block]):
    schema = block().input_schema.jsonschema()
    help_text = schema["properties"]["credentials"]["description"]
    assert "MAX plan" in help_text
    assert "Read-only" in help_text


def test_a_server_key_never_becomes_a_shared_credential(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("HOUSECALL_PRO_API_KEY", "server-key-must-not-be-shared")
    monkeypatch.setattr(AutoRegistry, "_providers", {})
    monkeypatch.setattr(AutoRegistry, "_default_credentials", [])
    monkeypatch.setattr(AutoRegistry, "_api_key_mappings", {})

    runpy.run_path(str(Path(__file__).with_name("_config.py")))

    provider = AutoRegistry.get_provider("housecall_pro")
    assert provider is not None
    assert provider.supported_auth_types == {"api_key"}
    assert AutoRegistry.get_all_credentials() == []
