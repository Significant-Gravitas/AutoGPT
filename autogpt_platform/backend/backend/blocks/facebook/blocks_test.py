"""Every Facebook block's own test inputs and mocks, run here because
load_all_blocks() leaves the blocks out when FACEBOOK_CLIENT_ID,
FACEBOOK_CLIENT_SECRET and FACEBOOK_CONFIG_ID are not all set, as in CI, so
test_block.py never reaches them."""

import os
import uuid

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks._person import PersonUse
from backend.blocks._utils import is_block_auth_configured
from backend.blocks.facebook import (
    comment_actions,
    comments,
    conversations,
    leads,
    messages,
)
from backend.blocks.facebook._config import _build_provider, facebook
from backend.sdk.registry import AutoRegistry
from backend.util.test import execute_block_test

BLOCKS = [
    cls
    for module in (comment_actions, comments, conversations, leads, messages)
    for cls in vars(module).values()
    if isinstance(cls, type)
    and issubclass(cls, Block)
    and cls.__module__ == module.__name__
]
_SETTINGS = ("FACEBOOK_CLIENT_ID", "FACEBOOK_CLIENT_SECRET", "FACEBOOK_CONFIG_ID")
_IS_CONFIGURED = all(map(os.getenv, _SETTINGS))


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
async def test_block_runs_its_own_test(block: type[Block]):
    await execute_block_test(block())


def test_every_block_is_named_as_people_read_it():
    assert sorted(cls().display_name for cls in BLOCKS) == [
        "Get New Facebook Comments",
        "Get New Facebook Leads",
        "Get New Messenger Conversations",
        "Hide Facebook Comment",
        "Reply to Facebook Comment",
        "Send Facebook Private Reply",
        "Send Messenger Message",
    ]


def test_whatever_other_people_notice_is_external():
    assert {cls().display_name: cls().effect for cls in BLOCKS} == {
        "Get New Facebook Comments": BlockEffect.READ,
        "Get New Facebook Leads": BlockEffect.READ,
        "Get New Messenger Conversations": BlockEffect.READ,
        "Hide Facebook Comment": BlockEffect.EXTERNAL,
        "Reply to Facebook Comment": BlockEffect.EXTERNAL,
        "Send Facebook Private Reply": BlockEffect.EXTERNAL,
        "Send Messenger Message": BlockEffect.EXTERNAL,
    }
    assert {cls.person_use for cls in BLOCKS} == {PersonUse.CANT_TELL}


def test_block_ids_are_unique_version_4_uuids():
    ids = {uuid.UUID(cls().id) for cls in BLOCKS}
    assert len(ids) == len(BLOCKS)
    assert {block_id.version for block_id in ids} == {4}


def test_each_block_asks_only_for_the_permissions_it_uses():
    page = {"pages_show_list", "pages_read_engagement"}
    scopes = {
        cls.__name__: next(
            iter(cls().input_schema.get_credentials_fields_info().values())
        ).required_scopes
        for cls in BLOCKS
    }
    assert scopes == {
        "FacebookGetNewLeadsBlock": page
        | {"leads_retrieval", "ads_management", "pages_manage_ads"},
        "FacebookGetNewConversationsBlock": page
        | {"pages_messaging", "pages_manage_metadata"},
        "FacebookSendMessageBlock": page | {"pages_messaging"},
        "FacebookSendPrivateReplyBlock": page | {"pages_messaging"},
        "FacebookGetNewCommentsBlock": page | {"pages_read_user_content"},
        "FacebookReplyToCommentBlock": page | {"pages_manage_engagement"},
        "FacebookHideCommentBlock": page | {"pages_manage_engagement"},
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
    assert facebook.name == "facebook"
    assert facebook.description
