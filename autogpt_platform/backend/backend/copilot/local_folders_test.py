"""Folder ids stay inside the range a stored grant accepts."""

import pytest

from backend.copilot.local_folders import MAX_FOLDER_ID, next_folder_id
from backend.copilot.model import ChatSessionMetadata


def _metadata(*ids: int) -> ChatSessionMetadata:
    metadata = ChatSessionMetadata()
    metadata.local_folders = [
        type("F", (), {"folder_id": f"f{n}"})()
        for n in ids  # type: ignore[misc]
    ]
    return metadata


def test_the_next_id_is_one_above_the_highest():
    assert next_folder_id(_metadata()) == "f1"
    assert next_folder_id(_metadata(1, 3)) == "f4"


def test_a_removed_highest_id_is_not_handed_back():
    metadata = _metadata(1)
    metadata.last_folder_number = 1
    assert next_folder_id(_metadata()) == "f1"
    metadata.local_folders = []
    assert next_folder_id(metadata) == "f2"


def test_an_id_past_the_range_falls_back_to_a_free_lower_one():
    assert next_folder_id(_metadata(MAX_FOLDER_ID, 1, 2)) == "f3"


def test_no_free_id_is_refused_rather_than_issued_out_of_range():
    with pytest.raises(ValueError):
        next_folder_id(_metadata(*range(1, MAX_FOLDER_ID + 1)))
