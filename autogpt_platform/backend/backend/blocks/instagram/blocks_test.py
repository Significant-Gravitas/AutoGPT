"""Every Instagram block's own test inputs and mocks, run here because
load_all_blocks() leaves the blocks out when INSTAGRAM_CLIENT_ID,
INSTAGRAM_CLIENT_SECRET and INSTAGRAM_CONFIG_ID are not all set, as in CI, so
test_block.py never reaches them."""

import os
import uuid

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks._person import PersonUse
from backend.blocks._utils import is_block_auth_configured
from backend.blocks.instagram import comments, media, messages
from backend.blocks.instagram._config import _build_provider, instagram
from backend.sdk.registry import AutoRegistry
from backend.util.test import execute_block_test

BLOCKS = [
    cls
    for module in (comments, media, messages)
    for cls in vars(module).values()
    if isinstance(cls, type)
    and issubclass(cls, Block)
    and cls.__module__ == module.__name__
]
_SETTINGS = ("INSTAGRAM_CLIENT_ID", "INSTAGRAM_CLIENT_SECRET", "INSTAGRAM_CONFIG_ID")
_IS_CONFIGURED = all(map(os.getenv, _SETTINGS))


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
async def test_block_runs_its_own_test(block: type[Block]):
    await execute_block_test(block())


def test_every_block_is_named_as_people_read_it():
    assert sorted(cls().display_name for cls in BLOCKS) == [
        "Get Instagram Comments",
        "List Instagram Posts and Reels",
        "Reply to Instagram Comment",
        "Send Instagram Direct Message",
        "Send Instagram Private Reply",
    ]


def test_whatever_another_person_reads_is_external():
    assert {cls.__name__: cls().effect for cls in BLOCKS} == {
        "InstagramGetMediaCommentsBlock": BlockEffect.READ,
        "InstagramListMediaBlock": BlockEffect.READ,
        "InstagramReplyToCommentBlock": BlockEffect.EXTERNAL,
        "InstagramSendDirectMessageBlock": BlockEffect.EXTERNAL,
        "InstagramSendPrivateReplyBlock": BlockEffect.EXTERNAL,
    }


def test_a_teams_expert_can_use_every_block():
    assert {cls.person_use for cls in BLOCKS} == {PersonUse.CANT_TELL}


def test_block_ids_are_unique_version_4_uuids():
    ids = {uuid.UUID(cls().id) for cls in BLOCKS}
    assert len(ids) == len(BLOCKS)
    assert {block_id.version for block_id in ids} == {4}


def test_each_block_asks_only_for_the_permissions_it_uses():
    basic = "instagram_basic"
    read_comments = "instagram_manage_comments"
    send_messages = "instagram_manage_messages"
    scopes = {
        cls.__name__: next(
            iter(cls().input_schema.get_credentials_fields_info().values())
        ).required_scopes
        for cls in BLOCKS
    }
    assert scopes == {
        "InstagramListMediaBlock": {basic},
        "InstagramGetMediaCommentsBlock": {basic, read_comments},
        "InstagramReplyToCommentBlock": {basic, read_comments},
        "InstagramSendPrivateReplyBlock": {basic, read_comments, send_messages},
        "InstagramSendDirectMessageBlock": {basic, send_messages},
    }


@pytest.mark.skipif(_IS_CONFIGURED, reason="this deployment has a Meta app")
@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
def test_without_a_meta_app_the_block_is_left_out(block: type[Block]):
    assert not is_block_auth_configured(block)


@pytest.mark.parametrize("missing", _SETTINGS)
def test_sign_in_needs_every_setting(monkeypatch: pytest.MonkeyPatch, missing: str):
    monkeypatch.setattr(AutoRegistry, "register_provider", lambda provider: None)
    for name in _SETTINGS:
        monkeypatch.setenv(name, "set")
    assert _build_provider().supported_auth_types == {"oauth2"}
    monkeypatch.delenv(missing)
    assert not _build_provider().supported_auth_types


def test_the_provider_says_what_it_is_for():
    assert instagram.name == "instagram"
    assert instagram.description
