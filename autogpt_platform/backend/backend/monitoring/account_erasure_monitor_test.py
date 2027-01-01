"""The stalled-erasure check: quiet while every claimed erasure finished,
pages with user IDs only for one claimed hours ago and not finished, naming
where each stopped as its last run recorded, and pages for each one at most
once a day."""

from unittest.mock import MagicMock

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from backend.data.account_erasure import stops as stops_module
from backend.monitoring import account_erasure_monitor as monitor
from backend.util.settings import Config

STALLED = "3f0b8c1e-4c2a-4f7e-9a51-0c6f2d8e1a77"
ALSO_STALLED = "9d4f6a2b-1c3e-4b5a-8f7d-2e6c0a9b1d34"
STOP = (
    "other_members: StoredFilesNotDeletedError: 1 of 2 stored files of member "
    "5b1e9c2d-7a4f-4e3b-8c6d-1f0a2b3c4d5e in organization "
    "8e2d4c6b-3a1f-4b5e-9d7c-0e1f2a3b4c5d are still in storage. Run again to "
    "retry from here."
)


@pytest.fixture
def wiring(mocker):
    db = MagicMock()
    db.stalled_account_erasures.return_value = []
    notifications = MagicMock()
    mocker.patch.object(monitor, "get_database_manager_client", return_value=db)
    mocker.patch.object(
        monitor, "get_notification_manager_client", return_value=notifications
    )
    mocker.patch.object(monitor, "recorded_stops", return_value={})
    sentry = mocker.patch.object(monitor, "sentry_capture_error")
    mocker.patch.dict(monitor._paged_at, clear=True)
    mocker.patch.object(monitor.config, "account_erasure_stall_alert_secs", 3 * 3600)
    return db, notifications, sentry


def test_it_pages_after_three_hours_by_default():
    assert Config.model_fields["account_erasure_stall_alert_secs"].default == 3 * 3600


def test_quiet_when_no_erasure_is_stalled(wiring):
    db, notifications, sentry = wiring

    result = monitor.report_stalled_account_erasures()

    assert "No stalled" in result
    db.stalled_account_erasures.assert_called_once_with(older_than_secs=3 * 3600)
    notifications.discord_system_alert.assert_not_called()
    sentry.assert_not_called()


def test_a_stalled_erasure_pages_with_its_user_id(wiring):
    db, notifications, sentry = wiring
    db.stalled_account_erasures.return_value = [STALLED, ALSO_STALLED]

    monitor.report_stalled_account_erasures()

    sentry.assert_called_once()
    error = sentry.call_args.args[0]
    assert isinstance(error, monitor.StalledAccountErasureException)
    # One Sentry issue for every stall: no IDs or counts in its text.
    assert STALLED not in str(error) and not str(error)[0].isdigit()
    message = notifications.discord_system_alert.call_args.args[0]
    assert message.startswith("2 account erasure(s) started over 3h ago")
    assert STALLED in message and ALSO_STALLED in message
    assert "@" not in message


def test_the_page_says_where_each_erasure_stopped(wiring, mocker):
    """A file storage can never delete stops every run at the same step: the
    page names that step and how many files are left, from the record the
    last run left, and an ID without one stays bare."""
    db, notifications, sentry = wiring
    db.stalled_account_erasures.return_value = [STALLED, ALSO_STALLED]
    stops = mocker.patch.object(monitor, "recorded_stops", return_value={STALLED: STOP})

    result = monitor.report_stalled_account_erasures()

    stops.assert_called_once_with([STALLED, ALSO_STALLED])
    message = notifications.discord_system_alert.call_args.args[0]
    assert message.endswith(f"User IDs: {STALLED} (stopped at {STOP}), {ALSO_STALLED}")
    assert f"{STALLED} (stopped at {STOP})" in result
    assert "other_members" not in str(sentry.call_args.args[0])


def test_the_page_goes_out_when_redis_cant_say_where_they_stopped(wiring, mocker):
    """The records are read on a client of their own with one short try, so a
    Redis that can't answer costs the page that try, not the shared client's
    retries."""
    db, notifications, sentry = wiring
    db.stalled_account_erasures.return_value = [STALLED]
    mocker.patch.object(monitor, "recorded_stops", stops_module.recorded_stops)
    connect = mocker.patch.object(
        stops_module, "connect_once", side_effect=RedisConnectionError("down")
    )

    monitor.report_stalled_account_erasures()

    connect.assert_called_once_with(stops_module.READ_TIMEOUT_SECONDS)
    sentry.assert_called_once()
    message = notifications.discord_system_alert.call_args.args[0]
    assert message.endswith(f"User IDs: {STALLED}")


def test_the_records_are_read_in_one_batch_however_many_stalled(wiring, mocker):
    """The page waits for one read of the records, so a slow Redis costs it
    that read's timeout, not one per stalled account."""
    db, notifications, _ = wiring
    db.stalled_account_erasures.return_value = [STALLED, ALSO_STALLED]
    mocker.patch.object(monitor, "recorded_stops", stops_module.recorded_stops)
    redis = MagicMock()
    redis.mget_nonatomic.return_value = [STOP, None]
    redis.get.side_effect = AssertionError("one read per account")
    mocker.patch.object(stops_module, "connect_once", return_value=redis)

    monitor.report_stalled_account_erasures()

    redis.mget_nonatomic.assert_called_once_with(
        [
            f"{stops_module.STOP_KEY_PREFIX}{STALLED}",
            f"{stops_module.STOP_KEY_PREFIX}{ALSO_STALLED}",
        ]
    )
    redis.close.assert_called_once()
    message = notifications.discord_system_alert.call_args.args[0]
    assert message.endswith(f"User IDs: {STALLED} (stopped at {STOP}), {ALSO_STALLED}")


def test_the_same_stall_pages_once_a_day_and_a_new_one_pages_again(wiring, mocker):
    db, notifications, sentry = wiring
    clock = mocker.patch.object(monitor, "monotonic", return_value=1000.0)
    db.stalled_account_erasures.return_value = [STALLED]

    monitor.report_stalled_account_erasures()
    monitor.report_stalled_account_erasures()
    assert notifications.discord_system_alert.call_count == 1

    # A new stall pages for itself alone, not the one paged already.
    db.stalled_account_erasures.return_value = [STALLED, ALSO_STALLED]
    monitor.report_stalled_account_erasures()
    assert notifications.discord_system_alert.call_count == 2
    page = notifications.discord_system_alert.call_args.args[0]
    assert page.startswith("1 account erasure(s)")
    assert ALSO_STALLED in page and STALLED not in page

    clock.return_value = 1000.0 + monitor._REPAGE_SECS
    monitor.report_stalled_account_erasures()
    assert notifications.discord_system_alert.call_count == 3
    assert sentry.call_count == 3


def test_a_page_that_failed_is_sent_again_on_the_next_check(wiring, caplog):
    """The IDs are logged even when the page fails."""
    db, notifications, _ = wiring
    db.stalled_account_erasures.return_value = [STALLED]
    notifications.discord_system_alert.side_effect = [ConnectionError("down"), None]

    with pytest.raises(ConnectionError):
        monitor.report_stalled_account_erasures()
    assert STALLED in caplog.text
    monitor.report_stalled_account_erasures()

    assert notifications.discord_system_alert.call_count == 2
