"""A deleted workspace file leaves the search index.

Workspace files are not embedded as they are written: the search backfill
indexes their names (``WorkspaceFileHandler``). What is left here is removing
a file's entry, legacy ones included, when the file is deleted.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import ContentType
from prisma.errors import ClientNotConnectedError

from backend.api.features.workspace import embeddings


@pytest.fixture
def copilot_executor_db(mocker):
    """Prisma disconnected in-process, the DatabaseManager client answering.

    Copilot tools write and delete workspace files from the copilot executor,
    which never connects Prisma (Sentry AUTOGPT-SERVER-9A2).
    """
    mocker.patch("backend.data.db.is_connected", return_value=False)
    for raw in ("query_raw_with_schema", "execute_raw_with_schema"):
        mocker.patch(
            f"backend.api.features.search.embeddings.{raw}",
            new=AsyncMock(side_effect=ClientNotConnectedError()),
        )

    db_manager = MagicMock()
    db_manager.delete_content_embedding = AsyncMock(return_value=True)
    mocker.patch(
        "backend.util.clients.get_database_manager_async_client",
        return_value=db_manager,
    )
    yield db_manager


async def test_a_deleted_file_leaves_the_index_without_prisma(
    copilot_executor_db, caplog
):
    await embeddings.delete_workspace_file_embedding("file-1", "user-1")

    assert "Failed to delete workspace file embedding" not in caplog.text
    copilot_executor_db.delete_content_embedding.assert_awaited_once_with(
        ContentType.WORKSPACE_FILE, "file-1", user_id="user-1"
    )
