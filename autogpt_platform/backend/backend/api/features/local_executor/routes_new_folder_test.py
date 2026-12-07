"""The folder chooser's New Folder, on the platform's side: what it sends a
computer, when it sends nothing, and how the computer's answer reaches the
person."""

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from autogpt_libs import auth
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.features.local_executor.routes import router
from backend.copilot.tools.local_pc_machine import (
    MachineConnectionStaleError,
    MachineControlError,
)
from backend.copilot.tools.local_pc_relay_protocol import (
    EXPECTED_RESPONSE_TYPES,
    SHIM_RESPONSE_TYPES,
    RelayPresence,
)

URL = "/api/copilot/executors/machine-1/directories/create"
ROUTES = "backend.api.features.local_executor.routes"
ASK = {
    "expected_connection_id": "connection-1",
    "browse_id": "browse-1",
    "directory_ref": "home-1",
    "name": "Reports",
}
MADE = {
    "type": "DIRECTORY_CREATE_RESPONSE",
    "payload": {
        "browse_id": "browse-1",
        "created": {
            "directory_ref": "reports-1",
            "name": "Reports",
            "path": "/Users/ada/Reports",
            "hidden": False,
        },
    },
}


@pytest.fixture(autouse=True)
def _local_pc_is_on():
    with patch(f"{ROUTES}.is_local_executor_enabled", AsyncMock(return_value=True)):
        yield


def _presence(*capabilities: str) -> RelayPresence:
    return RelayPresence(
        session_id="machine-scope",
        connection_id="connection-1",
        user_id="owner-1",
        client_id="autogpt-local-executor",
        hello={
            "connection_kind": "machine",
            "machine_id": "machine-1",
            "capabilities": list(capabilities),
        },
        expires_at=9_999_999_999,
    )


def _ask(
    body: dict[str, Any],
    rpc: AsyncMock,
    presence: RelayPresence | None = None,
):
    """The route's answer to `body`, with `rpc` standing in for the computer."""
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[auth.get_user_id] = lambda: "owner-1"
    connected = presence or _presence("directory_browse", "directory_create")
    with (
        patch(f"{ROUTES}.get_machine_presence", AsyncMock(return_value=connected)),
        patch(f"{ROUTES}.machine_rpc", rpc),
    ):
        return TestClient(app).post(URL, json=body)


def test_the_computer_is_sent_two_references_and_a_name_and_its_folder_comes_back() -> (
    None
):
    rpc = AsyncMock(return_value=MADE)

    response = _ask(ASK, rpc)

    assert response.status_code == 200
    assert response.json() == {
        "connection_id": "connection-1",
        "browse_id": "browse-1",
        "created": MADE["payload"]["created"],
    }
    rpc.assert_awaited_once()
    _presence_sent, message_type, payload = rpc.await_args.args
    assert message_type == "DIRECTORY_CREATE_REQUEST"
    assert payload == {
        "browse_id": "browse-1",
        "directory_ref": "home-1",
        "name": "Reports",
    }


@pytest.mark.parametrize(
    "more",
    [
        {"path": "/Users/ada/Reports"},
        {"parent_path": "/etc"},
        {"parents": True, "exist_ok": True},
        {"mode": 511},
    ],
)
def test_nothing_else_a_caller_adds_reaches_the_computer(more: dict[str, Any]) -> None:
    """The computer takes no path and drops a request with a field it does
    not know. A caller's extras stop here."""
    rpc = AsyncMock(return_value=MADE)

    response = _ask({**ASK, **more}, rpc)

    assert response.status_code == 200
    assert rpc.await_args.args[2] == {
        "browse_id": "browse-1",
        "directory_ref": "home-1",
        "name": "Reports",
    }


@pytest.mark.parametrize(
    "capabilities",
    [("directory_browse",), ("directory_browse", "files", "shell"), ()],
)
def test_a_computer_whose_app_cannot_make_folders_is_not_asked(
    capabilities: tuple[str, ...],
) -> None:
    """An app from before folders could be made drops the request without an
    answer, so the person would wait ten seconds for nothing."""
    rpc = AsyncMock(return_value=MADE)

    response = _ask(ASK, rpc, _presence(*capabilities))

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "code": "DIRECTORY_CREATE_UNSUPPORTED",
        "message": "AutoGPT on this computer needs an update before it can make "
        "folders from here.",
        "details": {},
        "show_message": False,
    }
    rpc.assert_not_awaited()


@pytest.mark.parametrize(
    ("code", "sentence", "status_code"),
    [
        ("DIRECTORY_NAME_INVALID", "A folder name can't contain / or \\.", 422),
        ("DIRECTORY_NAME_INVALID", "Give the folder a name.", 422),
        ("DIRECTORY_EXISTS", "A folder named “Reports” is already here.", 409),
        (
            "DIRECTORY_CREATE_LIMIT",
            "Too many folders were made from this window. Close it and open it "
            "again to make more.",
            409,
        ),
        ("DIRECTORY_UNAVAILABLE", "This account can't make folders here.", 409),
    ],
)
def test_the_computers_own_sentence_reaches_the_person_as_it_is(
    code: str, sentence: str, status_code: int
) -> None:
    rpc = AsyncMock(side_effect=MachineControlError(code, sentence, refused=True))

    response = _ask(ASK, rpc)

    assert response.status_code == status_code
    assert response.json()["detail"] == {
        "code": code,
        "message": sentence,
        "details": {},
        "show_message": True,
    }


@pytest.mark.parametrize(
    ("code", "message", "details", "status_code"),
    [
        # The chooser's references are over: it starts over, and this is no
        # sentence for a person.
        (
            "DIRECTORY_REFERENCE_INVALID",
            "The directory reference is invalid or expired",
            {},
            409,
        ),
        # The folder didn't answer in time, and may have been made anyway.
        (
            "DIRECTORY_UNAVAILABLE",
            "The folder didn't answer in time; try again later.",
            {"reason": "not_answering"},
            409,
        ),
        # No answer of the computer's at all.
        ("MACHINE_REQUEST_TIMEOUT", "no answer", {}, 502),
        ("CAPABILITY_NOT_GRANTED", "not granted", {}, 502),
    ],
)
def test_an_answer_that_is_no_sentence_for_the_person_says_so(
    code: str, message: str, details: dict[str, Any], status_code: int
) -> None:
    """The website shows a message only where the platform says it is the
    computer's sentence for the person; for the rest it has words of its
    own. Which is which is decided here and nowhere else."""
    rpc = AsyncMock(
        side_effect=MachineControlError(code, message, details=details, refused=True)
    )

    response = _ask(ASK, rpc)

    assert response.status_code == status_code
    assert response.json()["detail"] == {
        "code": code,
        "message": message,
        "details": details,
        "show_message": False,
    }


@pytest.mark.parametrize(
    "code",
    ["MACHINE_REQUEST_TIMEOUT", "INVALID_MACHINE_RESPONSE", "CAPABILITY_NOT_GRANTED"],
)
def test_a_failure_that_is_no_refusal_of_the_folder_is_a_bad_gateway(code: str) -> None:
    rpc = AsyncMock(side_effect=MachineControlError(code, "no answer"))

    response = _ask(ASK, rpc)

    assert response.status_code == 502
    assert response.json()["detail"]["code"] == code


def test_a_computer_that_reconnected_is_not_asked() -> None:
    rpc = AsyncMock(return_value=MADE)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[auth.get_user_id] = lambda: "owner-1"
    stale = AsyncMock(
        side_effect=MachineConnectionStaleError(
            "MACHINE_CONNECTION_STALE", "The Local PC executor reconnected"
        )
    )
    with (
        patch(f"{ROUTES}.get_machine_presence", stale),
        patch(f"{ROUTES}.machine_rpc", rpc),
    ):
        response = TestClient(app).post(URL, json=ASK)

    assert response.status_code == 409
    assert stale.await_args.kwargs["expected_connection_id"] == "connection-1"
    rpc.assert_not_awaited()


def test_an_answer_that_is_no_folder_is_never_echoed() -> None:
    """What comes back is the companion's data, which can name anything on
    the person's computer."""
    rpc = AsyncMock(
        return_value={
            "type": "DIRECTORY_CREATE_RESPONSE",
            "payload": {
                "browse_id": "browse-1",
                "created": {"name": "tax-return-2026"},
            },
        }
    )

    response = _ask(ASK, rpc)

    assert response.status_code == 502
    assert "tax-return" not in response.text


@pytest.mark.parametrize(
    "body",
    [
        {**ASK, "name": "x" * 1025},
        {key: value for key, value in ASK.items() if key != "name"},
        {key: value for key, value in ASK.items() if key != "directory_ref"},
        {**ASK, "directory_ref": ""},
        {**ASK, "directory_ref": None},
        {**ASK, "browse_id": None},
        {**ASK, "name": None},
    ],
)
def test_a_request_without_a_folder_to_make_it_in_or_a_name_is_not_sent(
    body: dict[str, Any],
) -> None:
    """The computer's top level has no reference: there is nothing to send
    for it."""
    rpc = AsyncMock(return_value=MADE)

    response = _ask(body, rpc)

    assert response.status_code == 422
    rpc.assert_not_awaited()


def test_an_empty_name_is_the_computers_to_answer() -> None:
    """So that the person reads the computer's sentence for it, as for every
    other name it won't take."""
    rpc = AsyncMock(
        side_effect=MachineControlError(
            "DIRECTORY_NAME_INVALID", "Give the folder a name.", refused=True
        )
    )

    response = _ask({**ASK, "name": ""}, rpc)

    assert response.status_code == 422
    assert response.json()["detail"]["message"] == "Give the folder a name."
    assert rpc.await_args.args[2]["name"] == ""


def test_where_local_pc_is_off_nothing_is_asked_of_any_computer() -> None:
    rpc = AsyncMock(return_value=MADE)
    with patch(f"{ROUTES}.is_local_executor_enabled", AsyncMock(return_value=False)):
        response = _ask(ASK, rpc)

    assert response.status_code == 404
    rpc.assert_not_awaited()


def test_the_relay_takes_the_computers_answer_for_a_new_folder() -> None:
    assert EXPECTED_RESPONSE_TYPES["DIRECTORY_CREATE_REQUEST"] == frozenset(
        {"DIRECTORY_CREATE_RESPONSE"}
    )
    assert "DIRECTORY_CREATE_RESPONSE" in SHIM_RESPONSE_TYPES
