"""What holds for every Sandbox.co.in block."""

import pytest

from backend.blocks._base import Block
from backend.blocks.sandbox_co_in import challans, gst_returns, gstin, pan
from backend.blocks.sandbox_co_in.challans import GetIndiaTaxChallanStatusBlock
from backend.blocks.sandbox_co_in.pan import VerifyIndiaPANBlock
from backend.util.test import execute_block_test

BLOCKS = [
    cls
    for module in (challans, gst_returns, gstin, pan)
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
        "Find India GSTINs by PAN",
        "Get India Tax Challan Status",
        "Look Up India GSTIN",
        "Track India GST Returns",
        "Verify India PAN",
    ]


def test_every_block_uses_the_one_sandbox_connection():
    for cls in BLOCKS:
        [info] = cls().input_schema.get_credentials_fields_info().values()
        assert info.provider == frozenset({"sandbox_co_in"}), cls.__name__
        assert info.supported_types == frozenset({"user_password"}), cls.__name__


@pytest.mark.parametrize(
    ("block", "field", "label"),
    [
        (VerifyIndiaPANBlock, "holder_consented", "Holder Consented"),
        (GetIndiaTaxChallanStatusBlock, "taxpayer_consented", "Taxpayer Consented"),
    ],
)
def test_the_consent_error_names_the_switch_as_the_form_shows_it(
    block: type[Block], field: str, label: str
):
    assert block().input_schema.jsonschema()["properties"][field]["title"] == label
