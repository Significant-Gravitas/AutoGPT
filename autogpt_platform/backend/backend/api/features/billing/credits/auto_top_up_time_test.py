"""That a save answers in time with everything slow, on a clock of the test's."""

import pytest

from backend.api.features.billing.credits.auto_top_up_time import SaveTime
from backend.data.stripe_client import (
    DEFAULT_TIMEOUT_SECONDS,
    StripeNotAsked,
    time_for_a_call,
)

# How long the frontend's proxy waits for an answer to start
# (RESPONSE_START_TIMEOUT_MS), and what the save's own reads and writes and the
# way there may take of it.
_PROXY_SECONDS = 30
_THE_REST_SECONDS = 4


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_with_everything_as_slow_as_can_be_a_save_is_answered_within_the_proxys_time():
    clock = _Clock()
    time = SaveTime(clock)
    came_in = clock.now

    clock.now += time.lock_wait_seconds
    with time.settling():
        # One moment more, and there would be no charge.
        clock.now += time_for_a_call("list", DEFAULT_TIMEOUT_SECONDS) - 0.001
    assert time.can_charge()
    with time.charging():
        clock.now += time_for_a_call("create", DEFAULT_TIMEOUT_SECONDS)
        with pytest.raises(StripeNotAsked):
            time_for_a_call("create", DEFAULT_TIMEOUT_SECONDS)

    assert clock.now - came_in <= _PROXY_SECONDS - _THE_REST_SECONDS


def test_looking_for_payments_leaves_the_charge_its_time():
    clock = _Clock()
    time = SaveTime(clock)

    with time.settling():
        clock.now += time_for_a_call("list", DEFAULT_TIMEOUT_SECONDS)
    assert not time.can_charge()

    with time.charging():
        assert time_for_a_call("create", DEFAULT_TIMEOUT_SECONDS) >= 5


def test_a_charge_is_never_begun_on_the_last_of_the_time():
    clock = _Clock()
    time = SaveTime(clock)

    clock.now += _PROXY_SECONDS - _THE_REST_SECONDS

    assert not time.can_charge()
    with time.charging(), pytest.raises(StripeNotAsked):
        time_for_a_call("create", DEFAULT_TIMEOUT_SECONDS)
