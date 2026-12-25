import asyncio
import contextlib
import logging
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.features.library.exceptions import FolderAlreadyExistsError
from backend.copilot.active_turns import SessionNotIdle
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_RUNNING,
    create_chat_session,
)
from backend.data.db_manager import DatabaseManager
from backend.data.skill_learning import LearningAccessError
from backend.util import service
from backend.util.clients import get_database_manager_async_client
from backend.util.test import SpinTestServer


@pytest.mark.asyncio(loop_scope="session")
async def test_a_refusal_defined_outside_util_exceptions_reaches_the_caller_at_once(
    server: SpinTestServer, setup_test_user: str
):
    """Both refusals are plain ``Exception``s defined beside their feature; the
    client must rebuild them, not retry them as 500s."""
    client = get_database_manager_async_client()
    # Untimed: the server may still be starting, and that is not what is measured.
    await client.health_check_async()
    name = f"Duplicate {uuid.uuid4()}"
    await client.create_folder(user_id=setup_test_user, name=name)

    with pytest.raises(FolderAlreadyExistsError):
        await asyncio.wait_for(
            client.create_folder(user_id=setup_test_user, name=name), timeout=20
        )
    with pytest.raises(LearningAccessError):
        await asyncio.wait_for(
            client.require_owned_source(setup_test_user, str(uuid.uuid4())),
            timeout=20,
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_scheduled_turn_refused_by_a_busy_chat_reaches_the_scheduler_by_type(
    server: SpinTestServer, setup_test_user: str
):
    """The scheduler skips the fire on ``SessionNotIdle`` and nothing else."""
    client = get_database_manager_async_client()
    await client.health_check_async()
    chat = await create_chat_session(setup_test_user, dry_run=False)
    assert await client.update_chat_session_status(
        session_id=chat.session_id, status=CHAT_STATUS_RUNNING
    )

    try:
        with pytest.raises(SessionNotIdle):
            await asyncio.wait_for(
                client.schedule_turn_if_live(
                    session_id=chat.session_id,
                    user_id=setup_test_user,
                    turn_id=str(uuid.uuid4()),
                    message="The daily message",
                    tool_call_id="scheduled",
                    tool_name="scheduled",
                    is_user_message=True,
                    organization_id=None,
                    team_id=None,
                    llm_auth_provider="platform",
                    llm_credential_id=None,
                ),
                timeout=20,
            )
    finally:
        # Left running, the chat holds one of the shared test user's slots.
        await client.update_chat_session_status(
            session_id=chat.session_id, status=CHAT_STATUS_IDLE
        )


def test_a_busy_chat_is_an_answer_and_not_a_logged_failure(
    caplog: pytest.LogCaptureFixture,
):
    app = FastAPI()
    DatabaseManager._register_exception_handlers(app)

    @app.post("/schedule_turn_if_live")
    async def schedule_turn_if_live():
        raise SessionNotIdle("chat-1")

    with contextlib.closing(TestClient(app, raise_server_exceptions=False)) as raw:
        with caplog.at_level(logging.WARNING, logger=service.logger.name):
            response = raw.post("/schedule_turn_if_live")

    assert response.status_code == 409
    assert response.json()["type"] == "SessionNotIdle"
    assert [r for r in caplog.records if r.name == service.logger.name] == []
