from unittest.mock import AsyncMock, patch

import pytest

from . import forget_marker


@pytest.mark.asyncio
async def test_a_forget_is_noted_for_its_own_user_only() -> None:
    await forget_marker.note_forget("user-a")

    assert await forget_marker.forgot_recently("user-a")
    assert not await forget_marker.forgot_recently("user-b")


@pytest.mark.asyncio
async def test_a_note_that_cannot_be_read_counts_as_a_forget() -> None:
    down = AsyncMock(side_effect=ConnectionError("redis down"))

    with patch.object(forget_marker, "get_redis_async", down):
        assert await forget_marker.forgot_recently("user-a")
