"""``attributed_usage`` refuses to decorate a function when the organization
its work counts in is unclear. Where the work it is told about counts is
tested with the spend counters, in
``backend/data/entitlement_limits_counters_test.py``."""

import pytest

from backend.copilot.org_cost_context import attributed_usage


async def _takes_org_id(user_id: str, *, org_id: str | None = None) -> None:
    pass


async def _takes_organization_id(
    user_id: str, *, organization_id: str | None = None
) -> None:
    pass


async def _takes_both(
    user_id: str, *, org_id: str | None = None, organization_id: str | None = None
) -> None:
    pass


async def _takes_no_user(*, org_id: str | None = None) -> None:
    pass


@pytest.mark.parametrize(
    "function, org_param, refusal",
    [
        (_takes_org_id, None, "count its usage there"),
        (_takes_organization_id, None, "count its usage there"),
        (_takes_organization_id, "org_id", "has no 'org_id' parameter"),
        (_takes_both, "org_id", "unclear which organization"),
        (_takes_both, "organization_id", "unclear which organization"),
        (_takes_no_user, "org_id", "no user_id parameter"),
    ],
    ids=[
        "an-org_id-it-isnt-told-about",
        "an-organization_id-it-isnt-told-about",
        "a-parameter-the-function-lacks",
        "two-organizations-org_id-named",
        "two-organizations-organization_id-named",
        "no-user-to-attribute-to",
    ],
)
def test_an_unclear_organization_is_refused_when_decorated(
    function, org_param: str | None, refusal: str
):
    with pytest.raises(TypeError, match=refusal):
        if org_param is None:
            attributed_usage(function)
        else:
            attributed_usage(org_param=org_param)(function)
