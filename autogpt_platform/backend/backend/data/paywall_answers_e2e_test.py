"""Every paywalled answer, account type by account type, is the one dev gave.

The one paid-feature check (``backend.data.entitlement``) replaced the per-user
paywall check of ``backend.copilot.rate_limit`` on every route and background
job. In an account's personal organization, where every account works while
organizations are off, the new check applies that account's own plan, so no
answer anyone gets may change.

This drives each kind of account the plan code tells apart through the real
app, served over HTTP, and the real database, with payments on and off:

- every route the paywall guards as a route dependency, found in the app's
  own route table;
- the routes that check the paywall in their handler (a chat's create, send,
  queue and continue; usage and its reset; search; the subscription status; the
  decision on a skill's proposed change; a change of a preset);
- the routes that check it after finding what they act on by id
  (``CHECKED_AFTER_THE_LOOKUP``: a chat, expert, webhook or scheduled chat),
  each on one of the account's own in the organization it works in, as with
  a made-up id they answer 404 before any check. Each is written under the
  name dev's route table gave it, so its line is dev's line;
- the checks of work that starts without a request: a workflow run started
  for a schedule, trigger or sub-run (``add_graph_execution``), a chat bot's
  turn, a queued Otto turn, and a memory dream pass.

Four more accounts name an organization on every request with ``X-Org-Id``
(and its default team with ``X-Team-Id``): a team organization with no plan,
one with a plan, one whose plan has ended, and the person's own personal
organization. The check is given no organization, so each answers by the
person's own plan, as dev does; their plans are chosen so that a team
organization's plan would answer otherwise. So the change that gives the
check the organization a request names changes these rows, and regenerates
them with ``--snapshot-update``.

It writes down what the paywall decided each time, one a line: refused, with
the refusal the person reads; retry later, with why; or let through. What a
route answers once let through depends on the route and on the environment
(its validation, an integration's configuration), not on the paywall, so it
isn't written, except a server error, written as one, so a check that crashed
can't pass for one that let the request through. Work started without a request is written as its check
returns or raises. It compares them all with ``snapshots/
paywall_answers.txt``, recorded on dev before the change with
``--snapshot-update``. It imports only what dev and the change both have, so
the same file ran on both.

Nothing it starts outlives it: at teardown it stops each chat it sent turns
and follow-ups in, as the app's Stop does, and each workflow run.
"""

import asyncio
import inspect
import json
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Literal, TypeVar

import httpx
import pytest
import pytest_asyncio
import uvicorn
from autogpt_libs.auth import RequestContext, get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute
from prisma.enums import SubscriptionTier
from prisma.models import (
    IntegrationWebhook,
    OrgAccessGrant,
    Organization,
    OrganizationSubscription,
    PaidUsageActivation,
    SubscriptionTrial,
    Team,
    User,
)
from pytest_snapshot.plugin import Snapshot

from backend.api.features.chat import routes as chat_routes
from backend.api.features.graphs.routes import CreateGraph
from backend.api.features.orgs.db import create_org
from backend.api.found_by_id_plan_e2e_test import ROUTES as FOUND_BY_ID_ROUTES
from backend.api.found_by_id_plan_e2e_test import Route as FoundById
from backend.api.found_by_id_plan_e2e_test import _expert, _webhook
from backend.api.paywall_routes_test import (
    CHECKED_AFTER_THE_LOOKUP,
    _routes_with_a_user,
)
from backend.api.rest_api import app
from backend.copilot import transports
from backend.copilot.dream.billing import check_dream_budget
from backend.copilot.model import ChatSession, create_chat_session
from backend.copilot.turn_queue import TurnCheck, turn_refusal
from backend.data.org_migration import personal_org_tenancy
from backend.data.user import get_or_create_user
from backend.executor.utils import add_graph_execution, stop_graph_execution
from backend.platform_linking.chat import evaluate_turn_gate
from backend.platform_linking.models import TurnDenial
from backend.usecases.sample import create_test_graph
from backend.util.clients import get_scheduler_client
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer

# Each kind of account the plan code tells apart: no plan; each paid tier;
# a trial running and one that ended; a paid plan whose activation is still
# being processed (its usage state isn't ready, which an HTTP gate answers
# with a 503); and someone with no plan of their own whom a team
# organization's plan covers, asking in their personal organization.
_TIERS = {
    "no_plan": SubscriptionTier.NO_TIER,
    "basic": SubscriptionTier.BASIC,
    "pro": SubscriptionTier.PRO,
    "max": SubscriptionTier.MAX,
    "business": SubscriptionTier.BUSINESS,
    "enterprise": SubscriptionTier.ENTERPRISE,
    "trial_running": SubscriptionTier.TRIAL,
    "trial_ended": SubscriptionTier.TRIAL,
    "activation_processing": SubscriptionTier.PRO,
    "covered_by_a_team_plan": SubscriptionTier.NO_TIER,
    "team_org_without_a_plan": SubscriptionTier.PRO,
    "team_org_with_a_plan": SubscriptionTier.NO_TIER,
    "team_org_whose_plan_ended": SubscriptionTier.PRO,
    "personal_org_named": SubscriptionTier.PRO,
}

# The organization each of the last four names on every request: a team one
# it owns, which an admin's grant lets it use, with no plan, a plan or a plan
# that has ended; or its own personal one.
_OrgPlan = Literal["none", "active", "ended", "personal"]
_ORG_PLANS: dict[str, _OrgPlan] = {
    "team_org_without_a_plan": "none",
    "team_org_with_a_plan": "active",
    "team_org_whose_plan_ended": "ended",
    "personal_org_named": "personal",
}
# Whoever grants them organizations: a staff account, here only named.
_ADMIN = "paywall-answers-admin"

# A placeholder for every id in a path: the paywall answers before the route
# reads it, and an entitled account then gets the route's own not-found or
# validation answer.
_ID = "00000000-0000-4000-8000-000000000000"
_PATH_VALUES = {"version": "1", "graph_version": "1", "provider": "github"}
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_TIME = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?"
)
_REQUEST_SECONDS = 30

T = TypeVar("T")


class _Account:
    def __init__(self, kind: str, user_id: str, email: str) -> None:
        self.kind = kind
        self.user_id = user_id
        self.email = email
        self.org_id: str | None = None
        self.team_id: str | None = None

    def payload(self) -> dict[str, str]:
        return {"sub": self.user_id, "role": "user", "email": self.email}

    def headers(self) -> dict[str, str]:
        """The scope it names on a request, if any."""
        if self.org_id is None:
            return {}
        named = {"X-Org-Id": self.org_id}
        if self.team_id is not None:
            named["X-Team-Id"] = self.team_id
        return named


@pytest_asyncio.fixture(loop_scope="session")
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """The real app over HTTP on a local port, so a turn's event stream
    answers with its headers rather than after its last event."""
    # Restored, not cleared: the session's SpinTestServer keeps its own
    # get_user_id override on this app.
    previous = dict(app.dependency_overrides)
    served = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=0, lifespan="off", log_level="warning"
        )
    )
    serving = asyncio.create_task(served.serve())
    # Inside the try: a server that fails to start is still stopped and
    # awaited, so it can't outlive the test.
    try:
        # Bounded: an app that can't start fails here, with its own error.
        async with asyncio.timeout(_REQUEST_SECONDS):
            while not served.started:
                if serving.done():
                    serving.result()
                    raise RuntimeError("the app stopped before it started serving")
                await asyncio.sleep(0.05)
        port = served.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=_REQUEST_SECONDS
        ) as c:
            yield c
    finally:
        served.should_exit = True
        await serving
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


class _Started:
    """What the test starts that would outlive it: workflow runs, and chats
    it sent turns and follow-ups in: each run as ``(user_id, id)``, each chat
    as the request its owner's Stop sends from it and its id."""

    def __init__(self) -> None:
        self.runs: list[tuple[str, str]] = []
        self.chats: list[tuple[RequestContext, str]] = []
        # Scheduled chats as ``(user_id, job id)``, and webhooks by id.
        self.scheduled_chats: list[tuple[str, str]] = []
        self.webhooks: list[str] = []


@pytest_asyncio.fixture(loop_scope="session")
async def started(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Started]:
    """Stopped at teardown: each chat as the app's Stop stops it (its turn,
    a queued turn and its follow-ups), then each workflow run."""
    started = _Started()
    yield started
    # No executor takes a turn here, so Stop needn't wait for one to confirm.
    monkeypatch.setattr(chat_routes, "_CANCEL_CONFIRM_TIMEOUT_SECONDS", 0)
    failures: list[Exception] = []
    for ctx, session_id in started.chats:
        try:
            await chat_routes.cancel_session_task(session_id, ctx.user_id, ctx)
        except Exception as exc:
            failures.append(exc)
    for user_id, run_id in started.runs:
        try:
            await stop_graph_execution(user_id, run_id)
        except Exception as exc:
            failures.append(exc)
    for user_id, job_id in started.scheduled_chats:
        try:
            await get_scheduler_client().delete_schedule(job_id, user_id=user_id)
        except Exception as exc:
            failures.append(exc)
    await IntegrationWebhook.prisma().delete_many(
        where={"id": {"in": started.webhooks}}
    )
    if failures:
        raise ExceptionGroup("Could not stop what the test started", failures)


@pytest.fixture
def chat_on_the_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deployment offers chats on its own model route, as the hosted
    platform does; this stack has no model key, so its dummy engine stands
    in. Without a route, a new chat is refused before its paywall."""
    monkeypatch.setattr(transports.config, "test_mode", True)


# The organization kinds hold real grants, read as the app reads them.
@pytest.mark.real_org_access
@pytest.mark.asyncio(loop_scope="session")
async def test_every_paywalled_answer_is_the_one_dev_gave(
    server: SpinTestServer,
    client: httpx.AsyncClient,
    set_platform_payment: Callable[[bool], None],
    chat_on_the_platform: None,
    started: _Started,
    snapshot: Snapshot,
):
    accounts = [await _account(kind) for kind in _TIERS]
    graphs = {a.kind: await _graph_of(server, a) for a in accounts}
    for account in accounts:
        await _give_plan(account)

    table: dict[str, dict] = {}
    for payments in (True, False):
        set_platform_payment(payments)
        setting = "payments on" if payments else "payments off"
        for account in accounts:
            table[f"{setting} | {account.kind}"] = {
                "routes behind the paywall": await _route_answers(client, account),
                "routes that check in their handler": await _handler_answers(
                    client, account, started
                ),
                "routes that check after their lookup": await _found_by_id_answers(
                    client, account, started
                ),
                "work started without a request": await _background_answers(
                    account, graphs[account.kind], started
                ),
            }

    # One answer a line, so a difference names its account and route.
    lines = [
        f"{row} | {asked} => {json.dumps(answer, sort_keys=True)}"
        for row, sections in table.items()
        for section in sections.values()
        for asked, answer in sorted(section.items())
    ]
    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match("\n".join(lines) + "\n", "paywall_answers.txt")


async def _account(kind: str) -> _Account:
    email = f"paywall-answers-{kind}-{uuid.uuid4().hex[:8]}@example.com"
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": email, "name": kind}
    )
    return _Account(kind, user.id, email)


async def _graph_of(server: SpinTestServer, account: _Account) -> str:
    """A workflow the account owns, made before its plan is set, as anyone
    made theirs while they had one."""
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=create_test_graph()), account.user_id
    )
    return graph.id


async def _give_plan(account: _Account) -> None:
    """The account's plan, written as the billing code writes it."""
    now = datetime.now(UTC)
    await User.prisma().update(
        where={"id": account.user_id},
        data={"subscriptionTier": _TIERS[account.kind]},
    )
    if account.kind in ("trial_running", "trial_ended"):
        ends = now + timedelta(days=5 if account.kind == "trial_running" else -1)
        await SubscriptionTrial.prisma().create(
            data={
                "userId": account.user_id,
                "offer": SafeJson(_trial_offer(now)),
                "stripeCustomerId": f"cus_{uuid.uuid4().hex[:12]}",
                "checkoutSuccessUrl": "https://example.com/ok",
                "checkoutCancelUrl": "https://example.com/cancel",
                "status": "trialing",
                "cardVerifiedAt": now - timedelta(days=3),
                "startedAt": now - timedelta(days=3),
                "consumedAt": now - timedelta(days=3),
                "endsAt": ends,
            }
        )
    if account.kind == "activation_processing":
        await PaidUsageActivation.prisma().create(
            data={
                "userId": account.user_id,
                "stripeSubscriptionId": f"sub_{uuid.uuid4().hex[:12]}",
                "stripeInvoiceId": f"in_{uuid.uuid4().hex[:12]}",
            }
        )
    if account.kind == "covered_by_a_team_plan":
        await _team_plan_for(account)
    if account.kind in _ORG_PLANS:
        await _org_for(account, _ORG_PLANS[account.kind], now)


def _trial_offer(now: datetime) -> dict:
    return {
        "version": "paywall-answers",
        "new_users_from": (now - timedelta(days=30)).isoformat(),
        "duration_days": 7,
        "tier": "PRO",
        "billing_cycle": "monthly",
        "daily_cost_limit": 250_000,
        "weekly_cost_limit": 1_000_000,
        "total_cost_limit": 1_000_000,
        "onboarding_credit_amount": 0,
        "price_id": "price_paywall_answers",
        "unit_amount": 2000,
        "currency": "usd",
    }


async def _team_plan_for(account: _Account) -> None:
    """A team organization the account owns, on an active BUSINESS plan an
    admin set, as sales sets one."""
    org = await create_org(
        "Covering Co",
        f"covering-{uuid.uuid4().hex[:8]}",
        account.user_id,
        description=None,
    )
    plan = {"planTier": "BUSINESS", "status": "active", "seats": 5}
    await OrganizationSubscription.prisma().upsert(
        where={"organizationId": org.id},
        data={"create": {"organizationId": org.id, **plan}, "update": plan},
    )


def _stop_context(chat: ChatSession) -> RequestContext:
    """The request the chat's owner sends to stop it: in the organization and
    team the chat lives in, which they own."""
    assert chat.organization_id is not None
    return RequestContext(
        user_id=chat.user_id,
        org_id=chat.organization_id,
        team_id=chat.team_id,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


async def _org_for(account: _Account, plan: _OrgPlan, now: datetime) -> None:
    """The organization the account names on every request, and its default
    team: its personal one, or a team one it owns with *plan*."""
    if plan == "personal":
        org_id = (
            await Organization.prisma().find_first_or_raise(
                where={"bootstrapUserId": account.user_id, "isPersonal": True}
            )
        ).id
    else:
        await OrgAccessGrant.prisma().create(
            data={"userId": account.user_id, "grantedByUserId": _ADMIN}
        )
        org_id = (
            await create_org(
                "Asking Co",
                f"asking-{uuid.uuid4().hex[:8]}",
                account.user_id,
                description=None,
            )
        ).id
        if plan != "none":
            ended = plan == "ended"
            await OrganizationSubscription.prisma().create(
                data={
                    "organizationId": org_id,
                    "planTier": "BUSINESS",
                    "status": "active",
                    "seats": 5,
                    **({"endsAt": now - timedelta(days=1)} if ended else {}),
                }
            )
    team = await Team.prisma().find_first_or_raise(
        where={"orgId": org_id, "isDefault": True}
    )
    account.org_id, account.team_id = org_id, team.id


def _signed_in(account: _Account) -> None:
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: account.user_id


def _paywalled_routes() -> list[tuple[str, str]]:
    """Every route with the paywall among its dependencies, by method and
    path. Found by the dependency's name, which the change kept, or that of the
    one that lets a read-only organization read."""
    found = set()
    for route in app.routes:
        if isinstance(route, APIRoute) and _depends_on_the_paywall(route.dependant):
            found.update((method, route.path) for method in route.methods)
    return sorted(found)


def _depends_on_the_paywall(dependant: Dependant) -> bool:
    return any(
        getattr(dep.call, "__name__", "")
        in ("enforce_payment_paywall", "enforce_payment_paywall_to_read")
        or _depends_on_the_paywall(dep)
        for dep in dependant.dependencies
    )


def _filled(path: str) -> str:
    return re.sub(
        r"\{([^}:]+)(:[^}]*)?\}",
        lambda m: _PATH_VALUES.get(m.group(1), _ID),
        path,
    )


async def _route_answers(client: httpx.AsyncClient, account: _Account) -> dict:
    _signed_in(account)
    return {
        f"{method} {path}": await _ask(
            client, method, _filled(path), headers=account.headers()
        )
        for method, path in _paywalled_routes()
    }


async def _handler_answers(
    client: httpx.AsyncClient, account: _Account, started: _Started
) -> dict:
    """The routes that decide in their handler, each with a request it would
    take; the chat's run on a chat of the account's own."""
    _signed_in(account)
    chat = await create_chat_session(
        account.user_id,
        dry_run=False,
        organization_id=account.org_id,
        team_id=account.team_id,
    )
    sid = chat.session_id
    started.chats.append((_stop_context(chat), sid))
    calls: list[tuple[str, str, dict]] = [
        ("POST", "/api/chat/sessions", {"json": {}}),
        ("GET", "/api/chat/usage", {}),
        ("POST", "/api/chat/usage/reset", {}),
        ("GET", "/api/search/global", {"params": {"q": "weekly report"}}),
        ("GET", "/api/credits/subscription", {}),
        (
            "POST",
            f"/api/chat/sessions/{sid}/messages/pending",
            {"json": {"message": "hi"}},
        ),
        ("POST", f"/api/chat/sessions/{sid}/continue", {"json": {}}),
        # Last: a turn it starts keeps the chat busy.
        ("POST", f"/api/chat/sessions/{sid}/stream", {"json": {"message": "hi"}}),
    ]
    answers = {}
    for method, path, kwargs in calls:
        label = f"{method} {path.replace(sid, '{session_id}')}"
        answers[label] = await _ask(
            client, method, path, headers=account.headers(), **kwargs
        )
    # Applying a skill's proposed change needs a plan, declining it doesn't.
    decision = "/api/skill-learning/skills/{name}/decisions/{version_id}"
    for action in ("apply", "keep_current"):
        answers[f"POST {decision} ({action})"] = await _ask(
            client,
            "POST",
            _filled(decision),
            headers=account.headers(),
            json={"action": action},
        )
    # Switching a trigger off doesn't either, any other change of it does.
    preset = "/api/library/presets/{preset_id}"
    for change, body in (
        ("another name", {"name": "Orders"}),
        ("switched off", {"is_active": False}),
    ):
        answers[f"PATCH {preset} ({change})"] = await _ask(
            client, "PATCH", _filled(preset), headers=account.headers(), json=body
        )
    return answers


async def _found_by_id_answers(
    client: httpx.AsyncClient, account: _Account, started: _Started
) -> dict:
    """The routes that check the paywall once they have found what they act on
    by id, each on one of the account's own in the organization it works in,
    with the request the route takes (``found_by_id_plan_e2e_test.ROUTES``).
    Written as the paywall decided: refused, retry later, or let through when
    the route gave the answer it gives once the plan lets someone through."""
    _signed_in(account)
    organization_id, team_id = await _works_in(account)
    chat = await create_chat_session(
        account.user_id,
        dry_run=False,
        organization_id=organization_id,
        team_id=team_id,
    )
    webhook = await _webhook(account, organization_id, team_id)
    started.webhooks.append(webhook)
    job = await get_scheduler_client().add_copilot_turn_schedule(
        user_id=account.user_id,
        message="Check the weekly numbers.",
        cron="0 9 * * 1",
        user_timezone="UTC",
        organization_id=organization_id,
        team_id=team_id,
    )
    started.scheduled_chats.append((account.user_id, job.id))
    found = {
        "chat": chat.session_id,
        "expert": await _expert(account, organization_id, team_id),
        "webhook": webhook,
        "scheduled chat": job.id,
    }
    answers = {}
    for listed in sorted(CHECKED_AFTER_THE_LOOKUP):
        route = _request_for(listed)
        target = found[route.finds]
        body = route.body and {
            key: target if value == "{id}" else value
            for key, value in route.body.items()
        }
        response = await client.request(
            route.method,
            route.path.replace("{id}", target),
            headers=account.headers(),
            json=body,
        )
        answers[listed] = _after_the_lookup(route, response)
    return answers


async def _works_in(account: _Account) -> tuple[str, str | None]:
    """The organization and team the account's requests name, or, naming
    none, its personal organization and default team, where they then act."""
    if account.org_id is not None:
        return account.org_id, account.team_id
    return await personal_org_tenancy(account.user_id)


def _request_for(listed: str) -> FoundById:
    """The request the route *listed* ("METHOD /path") takes, from the
    found-by-id test's table: exactly one there is served by it."""
    method = listed.split(" ", 1)[0]
    served = dict(_routes_with_a_user())[listed]
    [route] = [
        route
        for route in FOUND_BY_ID_ROUTES.values()
        if route.method == method
        and served.path_regex.match(route.path.replace("{id}", "x"))
    ]
    return route


def _after_the_lookup(route: FoundById, response: httpx.Response) -> dict | str:
    try:
        body = response.json()
    except ValueError:
        body = None
    status = response.status_code
    if status == 200 and isinstance(body, dict) and "skills" in body:
        said = "the expert"
    elif isinstance(body, dict) and "detail" in body:
        said = body["detail"]
    else:
        said = body
    if (status, said) == route.let_through:
        return "let through"
    if status in _DECIDED:
        return {_DECIDED[status]: _detail(said)}
    return {"answered": [status, _detail(said)]}


async def _ask(
    client: httpx.AsyncClient, method: str, url: str, **kwargs
) -> dict | str:
    """What the paywall decided, read from the answer's status and, for a
    refusal, its body: a turn's event stream runs until its turn ends, which
    no executor here does, so it is let through on its status alone. Any
    other server error is written as one, so a check that crashed can't pass
    for one that let the request through."""
    try:
        async with client.stream(method, url, **kwargs) as response:
            status = response.status_code
            if status in _DECIDED:
                await response.aread()
                return _decided(status, response.content)
            return {"error": status} if status >= 500 else "let through"
    except httpx.TimeoutException:
        pytest.fail(f"{method} {url} gave no answer within {_REQUEST_SECONDS} s")


# The answers the paywall gives itself: a refusal, and "try again shortly"
# while the plan's state can't be read yet.
_DECIDED = {402: "refused", 503: "retry later"}


def _decided(status: int, content: bytes) -> dict:
    try:
        body = json.loads(content) if content else None
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    return {_DECIDED[status]: _detail(detail)}


def _detail(detail: object) -> object:
    if isinstance(detail, str):
        return _TIME.sub("<time>", _UUID.sub("<id>", detail))
    if isinstance(detail, list):
        return sorted(
            "/".join(str(part) for part in error.get("loc", []))
            + ":"
            + str(error.get("type", ""))
            for error in detail
            if isinstance(error, dict)
        )
    if isinstance(detail, dict):
        return {key: _detail(value) for key, value in sorted(detail.items())}
    return detail


async def _background_answers(
    account: _Account, graph_id: str, started: _Started
) -> dict:
    """Each check as its caller sees it: what it returns, or the error it
    raises, which these checks leave to their callers to read."""
    user_id = account.user_id
    return {
        "a workflow run started for a schedule, trigger or sub-run": await _outcome(
            _run(user_id, graph_id, started), lambda _: "started"
        ),
        "a chat bot's turn": await _outcome(evaluate_turn_gate(user_id), _bot_turn),
        "a queued Otto turn": await _outcome(_turn_refusal(user_id), _queued_turn),
        "a memory dream pass": await _outcome(check_dream_budget(user_id), _dream),
    }


async def _outcome(check: Awaitable[T], read: Callable[[T], str]) -> str:
    try:
        return read(await check)
    except Exception as exc:
        return f"raised {type(exc).__name__}: {_detail(str(exc))}"


async def _run(user_id: str, graph_id: str, started: _Started) -> None:
    run = await add_graph_execution(
        graph_id=graph_id,
        user_id=user_id,
        inputs={"input_1": "a", "input_2": "b"},
    )
    started.runs.append((user_id, run.id))


def _dream(budget: tuple[bool, str | None]) -> str:
    allowed, skip = budget
    return "allowed" if allowed else f"refused: {skip}"


async def _turn_refusal(user_id: str) -> TurnCheck:
    # The change asks with the organization a turn runs in; a turn of the
    # account's own names none.
    if "org_id" in inspect.signature(turn_refusal).parameters:
        return await turn_refusal(user_id, "platform", None)
    return await turn_refusal(user_id, "platform")


def _bot_turn(denial: TurnDenial | None) -> str:
    return "allowed" if denial is None else f"refused: {denial.reason}"


def _queued_turn(check: TurnCheck) -> str:
    refusal = check.refusal
    return "allowed" if refusal is None else f"refused: {refusal.kind}"
