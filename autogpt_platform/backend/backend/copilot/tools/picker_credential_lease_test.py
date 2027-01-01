"""A block whose file comes from the Google picker, run in a chat on the real
credential locks: the login picked with the file is leased once, and it is the
one the block runs with."""

import asyncio
import socket
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from autogpt_libs.utils.synchronize import AsyncRedisKeyedMutex
from redis.asyncio.cluster import RedisCluster

from backend.blocks.google.sheets import GoogleSheetsWriteBlock
from backend.copilot.tools import helpers
from backend.copilot.tools.models import (
    BlockOutputResponse,
    ErrorResponse,
    SetupRequirementsResponse,
)
from backend.data import redis_client
from backend.data.model import CredentialsMetaInput, OAuth2Credentials
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.providers import ProviderName
from backend.util.request import HTTPClientError

# Only stops a hung test: a run that waits on its own lock never ends.
_HANG_SECONDS = 30


@pytest.mark.parametrize("picked", ["matched", "other"])
async def test_the_block_runs_with_the_picked_login(chat, picked):
    response = await chat.run({"_credentials_id": picked})

    assert isinstance(response, BlockOutputResponse), response
    assert chat.ran_with == [picked]
    assert chat.locked_while_running == [picked]
    assert await chat.locked_logins() == []


async def test_a_chained_file_runs_with_the_matched_login(chat):
    response = await chat.run({"_credentials_id": None})

    assert isinstance(response, BlockOutputResponse), response
    assert chat.ran_with == ["matched"]
    assert await chat.locked_logins() == []


async def test_a_file_without_a_login_asks_for_the_picker(chat):
    response = await chat.run({})

    assert isinstance(response, SetupRequirementsResponse), response
    assert chat.ran_with == []
    assert await chat.locked_logins() == []


@pytest.mark.parametrize("granted", [True, False])
async def test_an_expert_runs_only_with_a_login_it_was_granted(chat, mocker, granted):
    allowed = ["matched", "other"] if granted else ["matched"]
    mocker.patch(
        "backend.executor.auto_credentials.experts_db",
        return_value=MagicMock(
            expert_allowed_credential_ids=AsyncMock(return_value=allowed)
        ),
    )

    response = await chat.run({"_credentials_id": "other"}, expert_id="expert")

    assert chat.ran_with == (["other"] if granted else [])
    if not granted:
        assert isinstance(response, ErrorResponse)
        assert "not been granted to this expert" in response.message
    assert await chat.locked_logins() == []


@pytest.mark.parametrize("picked", ["matched", "other"])
@pytest.mark.parametrize("refused_at", ["refresh", "run"])
async def test_a_picked_login_google_refuses_gets_the_reconnect_card(
    chat, mocker, picked, refused_at
):
    refusal = HTTPClientError("revoked", 401)
    if refused_at == "refresh":
        mocker.patch.object(chat.manager, "get", AsyncMock(side_effect=refusal))
    else:
        mocker.patch.object(chat.block, "run", side_effect=refusal)

    response = await chat.run({"_credentials_id": picked})

    assert isinstance(response, SetupRequirementsResponse), response
    assert response.rejection is not None
    # "Work" is the matched login's title, so only its own refusal names it.
    assert ("'Work'" in response.message) == (picked == "matched")
    # The file keeps its login, so another account needs the file picked again.
    [file_input] = response.setup_info.requirements["inputs"]
    assert file_input["name"] == "spreadsheet"
    assert file_input["value"]["_credentials_id"] == picked
    assert "choose the file again" in response.message


@pytest.fixture
async def chat(mocker):
    try:
        socket.create_connection((redis_client.HOST, redis_client.PORT), 1).close()
    except OSError:
        pytest.skip("local redis cluster not reachable")
    redis = RedisCluster(
        host=redis_client.HOST,
        port=redis_client.PORT,
        password=redis_client.PASSWORD,
        address_remap=redis_client._address_remap,
        socket_connect_timeout=1,
        socket_timeout=1,
    )
    test = _PickerChat(mocker, redis)
    try:
        yield test
    finally:
        await test.mutex.release_all_locks()
        await redis.aclose()


class _PickerChat:
    """`execute_block` on the Sheets write block: only the stores, the billing
    and the call to Google are stubbed."""

    def __init__(self, mocker, redis: RedisCluster):
        self.user = f"picker-lease-test-{uuid4()}"
        self.redis = redis
        self.mutex = AsyncRedisKeyedMutex(redis)
        self.ran_with: list[str] = []
        self.locked_while_running: list[str] = []
        self.manager = IntegrationCredentialsManager()
        logins = {name: _google_login(name) for name in ("matched", "other")}
        mocker.patch.object(self.manager, "scoped", return_value=self.manager)
        mocker.patch.object(self.manager, "locks", AsyncMock(return_value=self.mutex))
        mocker.patch.object(
            self.manager.store,
            "get_creds_by_id",
            AsyncMock(side_effect=lambda _user, cred_id: logins.get(cred_id)),
        )
        mocker.patch.object(
            helpers, "IntegrationCredentialsManager", return_value=self.manager
        )
        workspace = MagicMock(
            get_or_create_workspace=AsyncMock(return_value=MagicMock(id="workspace"))
        )
        mocker.patch.object(helpers, "workspace_db", return_value=workspace)
        mocker.patch.object(helpers, "_bills_own_wallet", AsyncMock(return_value=True))
        mocker.patch.object(helpers, "block_usage_cost", return_value=(0, {}))
        self.block = GoogleSheetsWriteBlock()
        mocker.patch.object(self.block, "run", self._run_block)

    async def run(self, login: dict, expert_id: str | None = None):
        return await asyncio.wait_for(
            helpers.execute_block(
                block=self.block,
                block_id=self.block.id,
                input_data={
                    "spreadsheet": {
                        "id": "sheet",
                        "name": "Budget",
                        "mimeType": "application/vnd.google-apps.spreadsheet",
                        **login,
                    },
                    "range": "Sheet1!A1",
                    "values": [["1"]],
                },
                user_id=self.user,
                session_id="session",
                node_exec_id="node-exec",
                matched_credentials={
                    "credentials": CredentialsMetaInput(
                        id="matched",
                        title="Work",
                        provider=ProviderName.GOOGLE,
                        type="oauth2",
                    )
                },
                dry_run=False,
                expert_id=expert_id,
            ),
            timeout=_HANG_SECONDS,
        )

    async def locked_logins(self) -> list[str]:
        keys = [
            (name, str(self.manager._credentials_lock_key(self.user, name, *queue)))
            for name in ("matched", "other")
            for queue in ((), ("!time_sensitive",))
        ]
        return [name for name, key in keys if await self.redis.exists(key)]

    async def _run_block(self, input_data, *, credentials, **_kwargs):
        self.ran_with.append(credentials.id)
        self.locked_while_running = await self.locked_logins()
        yield "result", {"updated": 1}


def _google_login(name: str) -> OAuth2Credentials:
    return OAuth2Credentials(
        id=name,
        provider="google",
        access_token="access",
        refresh_token="refresh",
        scopes=[],
    )
