"""How many calendar weeks in a row a repeat delivered, counted back from its
latest delivered run. Pure."""

from datetime import UTC, datetime, timedelta

import pytest

from .deliveries import weeks_in_a_row

# A Friday morning in UTC; its week started on Monday 30 November.
NOW = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)


def _ago(*days: int) -> list[datetime]:
    return [NOW - timedelta(days=d) for d in days]


@pytest.mark.parametrize(
    "delivered, weeks",
    [
        ([], 0),
        (_ago(0), 1),
        (_ago(0, 7, 14), 3),
        # This week's run has not come yet: counted from last week's.
        (_ago(7, 14), 2),
        # A gap restarts the count.
        (_ago(0, 7, 21, 28), 2),
        # Two runs in one week count as one week.
        (_ago(0, 1, 7), 2),
        # The latest run is older than last week: the streak is over.
        (_ago(14, 21, 28), 0),
        # In any order.
        (_ago(14, 0, 7), 3),
    ],
)
def test_weeks_in_a_row_from_the_latest_delivery(delivered, weeks):
    assert weeks_in_a_row(delivered, NOW) == weeks


def test_a_week_starts_on_monday():
    """Sunday and the Monday after are two weeks; Monday and the Sunday
    after are one."""
    sunday = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    monday = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
    last_monday = datetime(2026, 11, 23, 12, 0, tzinfo=UTC)

    assert weeks_in_a_row([sunday, monday], NOW) == 2
    assert weeks_in_a_row([last_monday, sunday], NOW) == 1


def test_weeks_are_read_in_the_schedule_s_time_zone():
    """A run late on Sunday in Los Angeles is Monday in UTC: one week in the
    schedule's zone, two in UTC."""
    late_sunday = datetime(2026, 11, 30, 7, 0, tzinfo=UTC)
    monday = datetime(2026, 11, 23, 16, 0, tzinfo=UTC)

    assert weeks_in_a_row([monday, late_sunday], NOW, "America/Los_Angeles") == 1
    assert weeks_in_a_row([monday, late_sunday], NOW, None) == 2


def test_this_week_is_read_in_the_schedule_s_time_zone_too():
    """Early Monday in UTC is still Sunday in Los Angeles: a run the Monday
    before is last week's there, so the streak goes on."""
    monday_utc_early = datetime(2026, 11, 30, 3, 0, tzinfo=UTC)
    a_week_before = datetime(2026, 11, 16, 18, 0, tzinfo=UTC)

    assert weeks_in_a_row([a_week_before], monday_utc_early, "UTC") == 0
    assert weeks_in_a_row([a_week_before], monday_utc_early, "America/Los_Angeles") == 1


def test_a_zone_that_is_not_one_reads_as_utc():
    late_sunday = datetime(2026, 11, 30, 7, 0, tzinfo=UTC)
    monday = datetime(2026, 11, 23, 16, 0, tzinfo=UTC)

    assert weeks_in_a_row([monday, late_sunday], NOW, "Not/AZone") == 2
