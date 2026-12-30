from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

from backend.copilot.model import ChatSessionInfo, ChatSessionMetadata
from backend.copilot.shared_copy import share_as_copy

_PATH = "backend.copilot.shared_copy"


async def test_a_shared_copy_of_an_endpoint_chat_stays_on_its_endpoint():
    source = ChatSessionInfo(
        session_id="source",
        user_id="user-1",
        usage=[],
        started_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
        metadata=ChatSessionMetadata(
            llm_endpoint_id="lmstudio", llm_endpoint_model="qwen"
        ),
    )
    with (
        patch(f"{_PATH}.chat_db.create_chat_session", AsyncMock()) as create,
        patch(f"{_PATH}.participants_db.add_chat_participants", AsyncMock()),
    ):
        await share_as_copy(source, "user-1", [], "none", None)

    assert create.await_args is not None
    metadata = create.await_args.kwargs["metadata"]
    assert metadata.llm_endpoint_id == "lmstudio"
    assert metadata.llm_endpoint_model == "qwen"
