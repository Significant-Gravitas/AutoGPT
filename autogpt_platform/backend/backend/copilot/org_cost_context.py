"""The usage attribution of work that runs in an organization.

``trial_cost_context`` carries the attribution (which trial and which spend
counters a piece of work charges) and captures a person's own. Work that runs
in a team organization counts in the person's own counters there, apart from
their personal ones and from other organizations', and never toward their
personal trial: that attribution is captured here, through the entitlement
check that knows which organizations are team ones. ``rate_limit`` imports
``trial_cost_context``, so that module can't ask the check itself.
"""

from collections.abc import Awaitable, Callable
from functools import wraps
from inspect import Signature, signature
from typing import ParamSpec, TypeVar, overload

from pydantic import TypeAdapter

from backend.copilot.trial_cost_context import (
    TrialCostContext,
    capture_cost_context,
    get_trial_cost_context,
    trial_cost_context,
)
from backend.data.entitlement_limits import team_org_id_for

P = ParamSpec("P")
R = TypeVar("R")

# Parameter names that read as an organization. ``attributed_usage`` refuses a
# function with one it isn't told to count the work in.
_ORG_PARAMETERS = ("org_id", "organization_id")


async def capture_org_cost_context(
    user_id: str | None, org_id: str | None
) -> TrialCostContext:
    """The usage attribution of work *user_id* starts now in *org_id*.

    The attribution already in force wins, as in ``capture_cost_context``: a
    turn's tools and children keep the one the turn started under. In a team
    organization the usage counts in the person's own counters there and
    never toward their personal trial; elsewhere it is their own attribution.
    """
    if user_id is None or get_trial_cost_context(user_id) is not None:
        return await capture_cost_context(user_id)
    team = await team_cost_context(user_id, org_id)
    return team or await capture_cost_context(user_id)


async def team_cost_context(
    user_id: str, org_id: str | None
) -> TrialCostContext | None:
    """The attribution of usage *user_id* spends in *org_id* when that is a
    team organization: their counters there, and no personal trial. None for
    a personal organization, or none."""
    team_org_id = await team_org_id_for(user_id, org_id)
    if team_org_id is None:
        return None
    return TrialCostContext(user_id=user_id, trial_id=None, team_org_id=team_org_id)


@overload
def attributed_usage(
    function: Callable[P, Awaitable[R]], /
) -> Callable[P, Awaitable[R]]: ...


@overload
def attributed_usage(
    *, org_param: str
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]: ...


def attributed_usage(
    function: Callable[P, Awaitable[R]] | None = None,
    /,
    *,
    org_param: str | None = None,
) -> (
    Callable[P, Awaitable[R]]
    | Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]
):
    """Capture standalone/background work before its first provider request.

    The work runs for its ``user_id`` argument. ``@attributed_usage`` counts
    it in the person's own organization. ``@attributed_usage(org_param=...)``
    counts it in the organization that argument names, or the person's own
    when it is None.

    Decorating raises ``TypeError`` when that is unclear: *org_param* isn't a
    parameter, or the function has an ``org_id`` or ``organization_id``
    parameter that isn't *org_param*. So a parameter added for another reason
    can't move the work's spend.
    """
    if function is not None:
        return _attributed(function, org_param)

    def decorate(
        function: Callable[P, Awaitable[R]],
    ) -> Callable[P, Awaitable[R]]:
        return _attributed(function, org_param)

    return decorate


def _attributed(
    function: Callable[P, Awaitable[R]], org_param: str | None
) -> Callable[P, Awaitable[R]]:
    parameters = signature(function)
    _refuse_an_unclear_organization(function, parameters, org_param)
    optional_id = TypeAdapter(str | None)

    @wraps(function)
    async def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        arguments = parameters.bind(*args, **kwargs)
        arguments.apply_defaults()
        user_id = optional_id.validate_python(arguments.arguments["user_id"])
        org_id = (
            optional_id.validate_python(arguments.arguments[org_param])
            if org_param is not None
            else None
        )
        context = await capture_org_cost_context(user_id, org_id)
        async with trial_cost_context(user_id, context):
            return await function(*args, **kwargs)

    return wrapped


def _refuse_an_unclear_organization(
    function: Callable[..., object], parameters: Signature, org_param: str | None
) -> None:
    name = function.__qualname__
    names = parameters.parameters
    if "user_id" not in names:
        raise TypeError(f"{name} has no user_id parameter to attribute its usage to")
    if org_param is not None and org_param not in names:
        raise TypeError(f"{name} has no {org_param!r} parameter")
    others = [
        other for other in _ORG_PARAMETERS if other in names and other != org_param
    ]
    if not others:
        return
    if org_param is None:
        raise TypeError(
            f"{name} takes {others[0]!r}: count its usage there with "
            f"@attributed_usage(org_param={others[0]!r})"
        )
    raise TypeError(
        f"{name} takes {org_param!r} and {others[0]!r}: it is unclear which "
        "organization its usage counts in"
    )
