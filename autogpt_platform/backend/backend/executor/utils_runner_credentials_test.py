"""A run's credentials validate against the person running it, never the
workflow's owner (SECRT-3068).

A workflow someone shared with you keeps the credential its owner picked in
each node. Running it checks that credential, or the one you chose instead, in
your own store; the owner's store is never read.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.executor.utils import (
    CRED_ERR_UNKNOWN_PREFIX,
    _validate_node_input_credentials,
)

OWNERS_KEY = {"id": "owner-key", "provider": "prov", "type": "api_key"}
RUNNERS_KEY = {"id": "runner-key", "provider": "prov", "type": "api_key"}


def _credential(credentials_id: str) -> MagicMock:
    credential = MagicMock()
    credential.id = credentials_id
    credential.provider = "prov"
    credential.type = "api_key"
    return credential


def _schema() -> MagicMock:
    def _validate(value):
        meta = MagicMock()
        meta.id = value["id"]
        meta.provider = value["provider"]
        meta.type = value["type"]
        return meta

    credentials_type = MagicMock()
    credentials_type.model_validate.side_effect = _validate
    # The field takes the keys' provider and type, so each is checked as the
    # runner's or someone else's, not refused as the wrong kind.
    field_info = MagicMock(
        credential_reference_only=False,
        discriminator=None,
        provider=["prov"],
        supported_types={"api_key"},
    )
    field_info.requires_credentials.return_value = True
    schema = MagicMock()
    schema.get_credentials_fields.return_value = {"credentials": credentials_type}
    schema.get_credentials_fields_info.return_value = {"credentials": field_info}
    schema.get_auto_credentials_fields.return_value = {}
    schema.get_required_fields.return_value = {"credentials"}
    return schema


def _shared_workflow() -> MagicMock:
    """One node, holding the credential its owner picked."""
    node = MagicMock()
    node.id = "n1"
    node.block = MagicMock(input_schema=_schema())
    node.input_default = {"credentials": OWNERS_KEY}
    node.credentials_optional = False
    graph = MagicMock()
    graph.nodes = [node]
    return graph


@pytest.fixture
def stores(mocker):
    """Each person's own store: the owner has their key, the runner theirs."""
    keys = {"owner": [_credential("owner-key")], "runner": [_credential("runner-key")]}
    store = MagicMock()
    store.get_all_creds = AsyncMock(side_effect=lambda user_id: keys[user_id])
    store.scoped.return_value = store
    mocker.patch(
        "backend.executor.utils.get_integration_credentials_store",
        return_value=store,
    )
    return store


@pytest.mark.asyncio
async def test_the_owners_credential_is_unknown_to_someone_else(stores):
    errors, _ = await _validate_node_input_credentials(_shared_workflow(), "runner")

    assert errors == {"n1": {"credentials": f"{CRED_ERR_UNKNOWN_PREFIX}owner-key"}}
    stores.get_all_creds.assert_awaited_once_with("runner")


@pytest.mark.asyncio
async def test_the_runners_own_credential_validates_in_their_store(stores):
    errors, _ = await _validate_node_input_credentials(
        _shared_workflow(), "runner", {"n1": {"credentials": RUNNERS_KEY}}
    )

    assert errors == {}
    stores.get_all_creds.assert_awaited_once_with("runner")
