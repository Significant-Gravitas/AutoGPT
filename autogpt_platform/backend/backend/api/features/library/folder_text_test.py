"""A folder write is held to the rules of the request model that describes it,
whichever caller makes it, so a field that model declares is checked here too."""

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import prisma.models
import pytest

from backend.api.features.library import db as library_db
from backend.api.features.library.exceptions import FolderValidationError
from backend.util.text_limits import MAX_ID_LENGTH, MAX_NAME_LENGTH

REFUSED = {
    "create: name too long": ("create", "name", "n" * (MAX_NAME_LENGTH + 1)),
    "create: icon too long": ("create", "icon", "i" * (MAX_NAME_LENGTH + 1)),
    "create: color not #RRGGBB": ("create", "color", "red"),
    "create: parent_id too long": ("create", "parent_id", "p" * (MAX_ID_LENGTH + 1)),
    "update: name too long": ("update", "name", "n" * (MAX_NAME_LENGTH + 1)),
    "update: icon too long": ("update", "icon", "i" * (MAX_NAME_LENGTH + 1)),
    "update: color not #RRGGBB": ("update", "color", "red"),
}


class _Reached(Exception):
    """The write got as far as its query."""


@pytest.mark.parametrize("writer, field, value", REFUSED.values(), ids=REFUSED.keys())
async def test_text_the_request_model_refuses_is_refused_before_any_query(
    writer: str, field: str, value: str
):
    queried = AssertionError("queried")
    with _queries(write=queried, ownership=queried):
        with pytest.raises(FolderValidationError, match=field) as refused:
            await _write(writer, **{"name": "Folder", field: value})

    assert value not in str(refused.value)


@pytest.mark.parametrize("writer", ["create", "update"])
async def test_text_at_the_bounds_is_written(writer: str):
    at_bounds = {
        "name": "n" * MAX_NAME_LENGTH,
        "icon": "i" * MAX_NAME_LENGTH,
        "color": "#A1b2C3",
    }
    if writer == "create":
        at_bounds["parent_id"] = "p" * MAX_ID_LENGTH

    with _queries(write=_Reached()), pytest.raises(_Reached):
        await _write(writer, **at_bounds)


async def _write(writer: str, **supplied: str):
    if writer == "create":
        return await library_db.create_folder(user_id="user-1", **supplied)
    return await library_db.update_folder(folder_id="f-1", user_id="user-1", **supplied)


@contextmanager
def _queries(write: Exception, ownership: Exception | None = None):
    """The folder write raises *write*; a folder read raises *ownership*, or
    answers as if the folder were the user's."""
    client = MagicMock(
        create=AsyncMock(side_effect=write), update=AsyncMock(side_effect=write)
    )
    with (
        patch.object(prisma.models.LibraryFolder, "prisma", return_value=client),
        patch.object(library_db, "get_folder", AsyncMock(side_effect=ownership)),
    ):
        yield
