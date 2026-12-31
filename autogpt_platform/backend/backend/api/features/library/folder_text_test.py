"""A folder write is held to the rules of the request model that describes it,
whichever caller makes it, so a field that model declares is checked here too."""

from contextlib import asynccontextmanager, contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import prisma.models
import pytest

from backend.api.features.library import db as library_db
from backend.api.features.library import model as library_model
from backend.api.features.library.exceptions import FolderValidationError
from backend.util.text_limits import MAX_ID_LENGTH, MAX_NAME_LENGTH

WRITER_MODELS = {
    "create": library_model.FolderCreateRequest,
    "update": library_model.FolderUpdateRequest,
    "move": library_model.FolderMoveRequest,
}

_TOO_LONG_NAME = "n" * (MAX_NAME_LENGTH + 1)
_TOO_LONG_ID = "p" * (MAX_ID_LENGTH + 1)

REFUSED = {
    "create: name too long": ("create", "name", _TOO_LONG_NAME),
    "create: icon too long": ("create", "icon", _TOO_LONG_NAME),
    "create: color not #RRGGBB": ("create", "color", "red"),
    "create: parent_id too long": ("create", "parent_id", _TOO_LONG_ID),
    "update: name too long": ("update", "name", _TOO_LONG_NAME),
    "update: icon too long": ("update", "icon", _TOO_LONG_NAME),
    "update: color not #RRGGBB": ("update", "color", "red"),
    "move: target_parent_id too long": ("move", "target_parent_id", _TOO_LONG_ID),
}

AT_BOUNDS = {
    "create": {
        "name": "n" * MAX_NAME_LENGTH,
        "icon": "i" * MAX_NAME_LENGTH,
        "color": "#A1b2C3",
        "parent_id": "p" * MAX_ID_LENGTH,
    },
    "update": {
        "name": "n" * MAX_NAME_LENGTH,
        "icon": "i" * MAX_NAME_LENGTH,
        "color": "#A1b2C3",
    },
    "move": {"target_parent_id": "p" * MAX_ID_LENGTH},
}


class _Reached(Exception):
    """The write got as far as its query."""


@pytest.mark.parametrize("writer, field, value", REFUSED.values(), ids=REFUSED.keys())
async def test_a_value_the_request_model_refuses_is_refused_before_any_query(
    writer: str, field: str, value: str
):
    queried = AssertionError("queried")
    with _queries(write=queried, ownership=queried):
        with pytest.raises(FolderValidationError, match=field) as refused:
            await _write(writer, **{field: value})

    assert value not in str(refused.value)


@pytest.mark.parametrize("writer", AT_BOUNDS.keys())
async def test_values_at_the_bounds_are_written(writer: str):
    with _queries(write=_Reached()), pytest.raises(_Reached):
        await _write(writer, **AT_BOUNDS[writer])


@pytest.mark.parametrize("writer, model", WRITER_MODELS.items())
def test_every_field_the_model_declares_is_covered_at_its_own_write(
    writer: str, model: type
):
    """A field a request model gains has to reach this file, so the claim that the
    write checks what the model declares cannot go stale behind the call site."""
    refused = {field for named, field, _ in REFUSED.values() if named == writer}
    assert refused == set(model.model_fields)
    assert set(AT_BOUNDS[writer]) == set(model.model_fields)


@pytest.mark.parametrize(
    "writer, supplied",
    [("update", {"color": "#A1b2C3"}), ("create", {"name": "Folder"})],
    ids=["update: colour alone", "create: name alone"],
)
async def test_a_write_supplying_a_subset_of_its_fields_is_written(
    writer: str, supplied: dict[str, str]
):
    with _queries(write=_Reached()), pytest.raises(_Reached):
        await _write(writer, **supplied)


@pytest.mark.parametrize(
    "move",
    [
        lambda: library_db.move_folder(
            folder_id="f-1", user_id="user-1", target_parent_id=""
        ),
        lambda: library_db.bulk_move_agents_to_folder(
            agent_ids=["agent-1"], folder_id="", user_id="user-1"
        ),
    ],
    ids=["move folder", "bulk move workflows"],
)
async def test_an_empty_target_folder_is_refused_before_any_query(move):
    """Only None moves to the root: "" names no folder, and written as the
    parent it fails the foreign key, a 500 instead of a refusal."""
    queried = AssertionError("queried")
    agents = MagicMock(
        find_many=AsyncMock(side_effect=queried),
        update_many=AsyncMock(side_effect=queried),
    )
    with (
        _queries(write=queried, ownership=queried),
        patch.object(prisma.models.LibraryAgent, "prisma", return_value=agents),
        pytest.raises(FolderValidationError),
    ):
        await move()


async def _write(writer: str, **supplied: str):
    """Call *writer* with *supplied*, plus whatever else it requires."""
    if writer == "create":
        return await library_db.create_folder(
            user_id="user-1", **{"name": "Folder", **supplied}
        )
    if writer == "move":
        return await library_db.move_folder(
            folder_id="f-1", user_id="user-1", **supplied
        )
    return await library_db.update_folder(folder_id="f-1", user_id="user-1", **supplied)


@contextmanager
def _queries(write: Exception, ownership: Exception | None = None):
    """The folder write raises *write*; a folder read raises *ownership*, or
    answers as if the folder were the user's, in the write's own organization
    and team, had no subfolders, and left the user under the folder count
    limit."""
    # The user's folders are in the write's org and team, where the user still
    # works: a folder made in one without naming an org goes there too.
    client = MagicMock(
        create=AsyncMock(side_effect=write),
        update=AsyncMock(side_effect=write),
        update_many=AsyncMock(side_effect=write),
        find_many=AsyncMock(return_value=[]),
        find_first=AsyncMock(
            side_effect=ownership,
            return_value=MagicMock(organizationId="org-1", teamId="team-1"),
        ),
        count=AsyncMock(return_value=0),
    )
    folder = MagicMock(organization_id="org-1", team_id="team-1")

    @asynccontextmanager
    async def transaction():
        yield MagicMock(execute_raw=AsyncMock())

    with (
        patch.object(prisma.models.LibraryFolder, "prisma", return_value=client),
        patch.object(library_db, "transaction", transaction),
        patch.object(
            library_db,
            "get_folder",
            AsyncMock(side_effect=ownership, return_value=folder),
        ),
        patch.object(
            library_db,
            "_get_folder",
            AsyncMock(side_effect=ownership, return_value=folder),
        ),
        patch.object(library_db, "is_active_member", AsyncMock(return_value=True)),
        # The write tags the row with the user's org, which this user does not have.
        patch.object(
            library_db,
            "tenancy_for_new_row",
            AsyncMock(return_value=("org-1", "team-1")),
        ),
    ):
        yield
