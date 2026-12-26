from unittest.mock import AsyncMock, Mock

import pytest
import pytest_mock
from prisma.models import UserOnboarding

from backend.util.exceptions import DatabaseError

FAILING_REWARDS = pytest.mark.parametrize(
    "failing", ["the proof read", "the payout", "the hold"]
)


def fail_onboarding_reward(mocker: pytest_mock.MockFixture, failing: str) -> AsyncMock:
    """Have the real ``complete_onboarding_step`` fail at *failing*, without a
    database. Returns the call that raises."""
    row = Mock(spec=UserOnboarding, completedSteps=[], rewardedFor=[], heldRewards=[])
    broken = AsyncMock(side_effect=DatabaseError("database down"))
    hold = broken if failing == "the hold" else AsyncMock(return_value=1)
    proof = broken if failing == "the proof read" else AsyncMock()
    proof.return_value = failing == "the payout"
    module = "backend.data.onboarding"
    table = mocker.patch(f"{module}.UserOnboarding.prisma").return_value
    table.update, table.update_many = AsyncMock(), hold
    for name, stand_in in {
        "ensure_user_onboarding": AsyncMock(return_value=row),
        "user_proved_email": proof,
        "get_user_credit_model": broken,
        "_send_onboarding_notification": AsyncMock(),
    }.items():
        mocker.patch(f"{module}.{name}", stand_in)
    return broken
