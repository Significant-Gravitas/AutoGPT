import pytest

from backend.api.features.local_executor.oauth_app import RegistrationCheck

from . import register_local_executor_app as cli

CLIENT_ID = "autogpt-local-executor"


def _patch(mocker, outcome="created", check=None):
    mocker.patch("backend.data.db.connect")
    disconnect = mocker.patch("backend.data.db.disconnect")
    ensure = mocker.patch.object(
        cli, "ensure_local_executor_oauth_app", return_value=outcome
    )
    mocker.patch.object(
        cli,
        "check_local_executor_oauth_app",
        return_value=check or RegistrationCheck(client_id=CLIENT_ID, registered=True),
    )
    return ensure, disconnect


async def test_registers_the_app_without_an_owner(mocker, capsys):
    ensure, disconnect = _patch(mocker)

    assert await cli._run() == 0

    ensure.assert_awaited_once_with(None)
    disconnect.assert_awaited_once()
    assert "Registered the Local PC app" in capsys.readouterr().out


async def test_a_second_run_leaves_the_app_alone_and_succeeds(mocker, capsys):
    _patch(mocker, outcome="existing")

    assert await cli._run() == 0

    assert "already registered" in capsys.readouterr().out


async def test_an_app_that_cannot_sign_in_fails_the_run(mocker, capsys):
    check = RegistrationCheck(
        client_id=CLIENT_ID, registered=True, problems=["it is turned off"]
    )
    _, disconnect = _patch(mocker, outcome="existing", check=check)

    assert await cli._run() == 1

    assert "it is turned off" in capsys.readouterr().err
    disconnect.assert_awaited_once()


async def test_a_registration_that_raises_disconnects_and_fails_the_run(mocker):
    """The installer reads a non-zero exit as a failed step: an exception out
    of the run is one, and the connection is closed first."""
    ensure, disconnect = _patch(mocker)
    ensure.side_effect = ConnectionError("database unavailable")

    with pytest.raises(ConnectionError):
        await cli._run()

    disconnect.assert_awaited_once()
