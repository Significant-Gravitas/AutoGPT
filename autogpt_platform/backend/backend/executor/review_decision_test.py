"""A person's answer to a review decides the step it was asked about, on the
real stack: the database, RabbitMQ, the Redis cluster lock and the executor.

The answer stored on a step is read before its safe mode, which only decides
whether to ask when the step has no answer. A rejection stops the step whatever
the safe mode, or the queue message that runs it, says now; an "approve future"
stands in only for a step that has no answer of its own.

Only the Human In The Loop block asks. A step that paused for a review before
workflow steps stopped pausing keeps its review: answered, it runs or stops as
the answer says, and while the review waits, the step waits with it.

The tests only decide when a delivery reaches the queue; what each piece of
the code under test does with it is never patched out.
"""

import uuid
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncIterator, Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import ReviewStatus
from prisma.models import (
    AgentGraphExecution,
    AgentNodeExecution,
    LibraryAgent,
    PendingHumanReview,
)
from pydantic import BaseModel, SecretStr

from backend.api.features.graph_executions.review.model import ReviewItem
from backend.api.features.graph_executions.review.service import process_reviews
from backend.api.features.library.db import get_library_agent_by_graph_id
from backend.blocks.basic import StoreValueBlock
from backend.blocks.email_block import SendEmailBlock
from backend.blocks.helpers.review import SAFE_MODE_OFF_MESSAGE
from backend.blocks.human_in_the_loop import HumanInTheLoopBlock
from backend.blocks.io import AgentInputBlock
from backend.blocks.iteration import StepThroughItemsBlock
from backend.copilot.constants import (
    COPILOT_NODE_EXEC_ID_SEPARATOR,
    COPILOT_NODE_PREFIX,
)
from backend.copilot.tools._test_data import make_session
from backend.copilot.tools.models import BlockOutputResponse, ErrorResponse
from backend.copilot.tools.resume_capability import ResumeCapabilityTool
from backend.copilot.tools.run_block import RunBlockTool
from backend.data import execution, graph
from backend.data.execution import ExecutionStatus
from backend.data.human_review import (
    get_or_create_human_review,
    get_pending_reviews_for_execution,
    process_all_reviews_for_execution,
)
from backend.data.model import User, UserPasswordCredentials
from backend.executor.admin_requeue_test import (
    _assert_ran_once,
    _assert_waiting_for_review,
    _create_graph,
    _deliver,
    _graph_with_a_review,
    _let_the_executor_catch_up,
    _node_execs,
    _node_of,
    _requeue,
    _row_in,
    _set_safe_mode,
    _start_with_delivery_held,
    _wait_for,
)
from backend.integrations.credentials_store import IntegrationCredentialsStore
from backend.usecases.sample import create_test_user
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer, wait_execution

HITL = "human_in_the_loop_safe_mode"
# The setting Otto's workflow builder turned on for every workflow it saved,
# before steps stopped pausing; library entries saved then still hold it.
RETIRED_SETTING = "sensitive_action_safe_mode"
REJECTION = "Not this one"
# What the email step answers when it runs: it refuses the port before it
# connects anywhere, so a step that runs is seen without a message leaving.
EMAIL_STEP_RAN = "SMTP port 1 is not allowed"
EMAIL = {
    "to_email": "someone@example.com",
    "subject": "Checkout is down",
    "body": "The checkout is down.",
    "config": {"smtp_server": "smtp.example.com", "smtp_port": 1},
}
SENT_EMAIL = {**EMAIL, "config": {"smtp_server": "smtp.example.com", "smtp_port": 25}}


@pytest.fixture(autouse=True)
def _runners_belong_to_their_org():
    """Check memberships for real: the executor service checks a run's
    org/team in its own process."""


@pytest.fixture(autouse=True)
def _default_team_untenanted():
    """Look up the user's own org and team for real, as production does."""


@pytest.mark.asyncio(loop_scope="session")
async def test_a_rejected_step_stays_stopped_after_the_safe_mode_is_turned_off(
    server: SpinTestServer,
):
    """The run stopped for review; the user turned the safe mode off, then
    rejected the step. The resume carries the safe mode as it is now, off, and
    the step must still not run."""
    user = await create_test_user()
    gated = await _review_workflow(server, user)
    await _set_safe_mode(user, gated.workflow, HITL, on=True)
    run = await _start(server, user, gated)
    await _wait_for(
        lambda: _row_in(run.id, ExecutionStatus.REVIEW), "the run to reach review"
    )
    await _set_safe_mode(user, gated.workflow, HITL, on=False)

    review = await _answer(user, run.id, approved=False)
    await _wait_for(lambda: _ended(run.id), "the run to end")

    await _assert_stopped_by_the_rejection(user, run.id, gated, review)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approve_future_on_another_item_does_not_run_a_rejected_one(
    server: SpinTestServer,
):
    """One step stopped for review twice, once per item. The user rejected the
    first item and approved the second with "approve future" for that step.
    The approval stands in for later items with no answer of their own; the
    first item has one, a rejection, and must not run."""
    user = await create_test_user()
    test_graph = await _create_graph(server, _graph_reviewing_each_item(), user)
    run = await server.agent_server.test_execute_graph(
        user_id=user.id,
        graph_id=test_graph.id,
        graph_version=test_graph.version,
        node_input={"items": ["first", "second"]},
    )
    await _wait_for(
        lambda: _row_in(run.id, ExecutionStatus.REVIEW), "the run to reach review"
    )
    reviews = {
        r.payload: r for r in await get_pending_reviews_for_execution(run.id, user.id)
    }
    assert set(reviews) == {"first", "second"}

    await process_reviews(
        user.id,
        [
            ReviewItem(
                node_exec_id=reviews["first"].node_exec_id,
                approved=False,
                message=REJECTION,
            ),
            ReviewItem(
                node_exec_id=reviews["second"].node_exec_id,
                approved=True,
                auto_approve_future=True,
            ),
        ],
    )
    await wait_execution(user.id, run.id, 60)

    store = _node_of(test_graph, StoreValueBlock)
    stored = [
        ne.input_data.get("input")
        for ne in await _node_execs(user, run.id)
        if ne.node_id == store and ne.status == ExecutionStatus.COMPLETED
    ]
    assert stored == ["second"], f"the rejected item ran: {stored}"
    await _assert_answered(reviews["first"].node_exec_id, ReviewStatus.REJECTED)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_late_original_with_a_stale_safe_mode_does_not_run_a_rejected_step(
    server: SpinTestServer,
):
    """The run was queued while the safe mode was off, and its original queue
    message, only late, still carries that. The user turned the safe mode on,
    an admin requeue ran the run up to a review, and the user rejected it. The
    rejection puts the run back in the queue, and the late original reaches
    the executor before the resume's own message does. It must not run the
    rejected step on its stale safe mode, and the rejection must stand."""
    user = await create_test_user()
    gated = await _review_workflow(server, user)
    await _set_safe_mode(user, gated.workflow, HITL, on=False)
    original: list[dict[str, Any]] = []
    run = await _start_with_delivery_held(
        server, user, gated.workflow, gated.inputs, original
    )
    await _set_safe_mode(user, gated.workflow, HITL, on=True)
    assert (await _requeue(run.id)).requeued_count == 1
    await _wait_for(
        lambda: _row_in(run.id, ExecutionStatus.REVIEW), "the run to reach review"
    )

    resume: list[dict[str, Any]] = []
    with _publishing_held(resume):
        review = await _answer(user, run.id, approved=False)
    assert resume and await _row_in(run.id, ExecutionStatus.QUEUED)

    await _deliver(original)
    await _wait_for(lambda: _ended(run.id), "the late original to run the run")
    await _deliver(resume)
    await _let_the_executor_catch_up(server, user, run.id)

    await _assert_stopped_by_the_rejection(user, run.id, gated, review)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_stale_delivery_never_runs_a_step_whose_review_still_waits(
    server: SpinTestServer,
):
    """The run was queued while the safe mode was off. The user turned it on,
    an admin requeue ran the run up to a review, and the review still waits.
    An executor pod from before #15328 resumes such a run from any delivery
    (#15328's rollout window), and the late original then runs it with the
    safe mode it was queued with, off. The step must keep waiting for its
    answer, the review must stay unanswered and the run parked."""
    user = await create_test_user()
    gated = await _review_workflow(server, user)
    await _set_safe_mode(user, gated.workflow, HITL, on=False)
    original: list[dict[str, Any]] = []
    run = await _start_with_delivery_held(
        server, user, gated.workflow, gated.inputs, original
    )
    await _set_safe_mode(user, gated.workflow, HITL, on=True)
    assert (await _requeue(run.id)).requeued_count == 1
    await _wait_for(
        lambda: _row_in(run.id, ExecutionStatus.REVIEW), "the run to reach review"
    )

    # What such a pod does with a delivery that finds the run in REVIEW.
    await AgentGraphExecution.prisma().update(
        where={"id": run.id}, data={"executionStatus": ExecutionStatus.QUEUED}
    )
    await _deliver(original)
    await _wait_for(lambda: _settled(run.id), "the late original to run the run")
    await _let_the_executor_catch_up(server, user, run.id)

    await _assert_waiting_for_review(user, run.id, gated.step)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approved_step_runs_once_with_the_reviewers_data(
    server: SpinTestServer,
):
    """The user edited the data under review and approved it, after turning
    the safe mode off. The step runs once, on the data the user approved."""
    user = await create_test_user()
    test_graph = await _create_graph(server, _graph_with_a_review(), user)
    await _set_safe_mode(user, test_graph, HITL, on=True)
    run = await server.agent_server.test_execute_graph(
        user_id=user.id,
        graph_id=test_graph.id,
        graph_version=test_graph.version,
        node_input={"value": "draft"},
    )
    await _wait_for(
        lambda: _row_in(run.id, ExecutionStatus.REVIEW), "the run to reach review"
    )
    await _set_safe_mode(user, test_graph, HITL, on=False)

    await _answer(user, run.id, approved=True, reviewed_data="edited")
    await wait_execution(user.id, run.id, 60)

    await _assert_ran_once(user, run.id, test_graph)
    store = _node_of(test_graph, StoreValueBlock)
    (stored,) = [
        ne.input_data.get("input")
        for ne in await _node_execs(user, run.id)
        if ne.node_id == store
    ]
    assert stored == "edited"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("on", [True, False], ids=["safe_mode_on", "safe_mode_off"])
async def test_a_step_with_no_answer_asks_only_when_the_safe_mode_is_on(
    server: SpinTestServer, on: bool
):
    user = await create_test_user()
    gated = await _review_workflow(server, user)
    await _set_safe_mode(user, gated.workflow, HITL, on=on)
    run = await _start(server, user, gated)

    if on:
        await _wait_for(
            lambda: _row_in(run.id, ExecutionStatus.REVIEW),
            "the run to reach review",
        )
        await _assert_waiting_for_review(user, run.id, gated.step)
        return

    await _wait_for(lambda: _ended(run.id), "the run to end")
    assert not await PendingHumanReview.prisma().find_many(
        where={"graphExecId": run.id}
    )
    await _assert_ran_once(user, run.id, gated.workflow)
    (asked,) = await _execs_of(user, run.id, gated.reviewed)
    assert asked.output_data.get("review_message") == [SAFE_MODE_OFF_MESSAGE]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "retired_setting_on", [False, True], ids=["new_entry", "entry_from_before"]
)
async def test_a_send_step_runs_without_asking(
    server: SpinTestServer, retired_setting_on: bool
):
    """A workflow's email step runs as it comes, with no review, even when the
    workflow's library entry still holds the setting that used to pause it."""
    user = await create_test_user()
    async with _an_smtp_login(user) as login:
        gated = await _email_workflow(server, user, login)
        if retired_setting_on:
            await _store_settings(
                user, gated.workflow, {HITL: True, RETIRED_SETTING: True}
            )
        run = await _start(server, user, gated)
        await _wait_for(lambda: _ended(run.id), "the run to end")

    assert not await PendingHumanReview.prisma().find_many(
        where={"graphExecId": run.id}
    )
    (email,) = await _execs_of(user, run.id, gated.step)
    assert EMAIL_STEP_RAN in str(email.output_data.get("error"))


@pytest.mark.asyncio(loop_scope="session")
async def test_a_step_paused_before_the_change_stays_stopped_when_rejected(
    server: SpinTestServer,
):
    """The email step paused for review before steps stopped pausing. The user
    rejects it now: the run resumes, and the step must not run."""
    user = await create_test_user()
    async with _an_smtp_login(user) as login:
        gated, run = await _paused_before_the_change(server, user, login, [])

        review = await _answer(user, run.id, approved=False)
        await _wait_for(lambda: _ended(run.id), "the run to end")

    await _assert_stopped_by_the_rejection(user, run.id, gated, review)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("edited", [False, True], ids=["as_shown", "edited"])
async def test_a_step_paused_before_the_change_runs_as_approved(
    server: SpinTestServer, edited: bool
):
    """The email step paused for review before steps stopped pausing. The user
    approves it now, as shown or edited: the step runs once, on the input the
    user approved, with the login the run resolved."""
    user = await create_test_user()
    async with _an_smtp_login(user) as login:
        gated, run = await _paused_before_the_change(server, user, login, [])
        (paused,) = await _execs_of(user, run.id, gated.step)
        reviewed = (
            {**paused.input_data, "config": {**EMAIL["config"], "smtp_port": 2}}
            if edited
            else None
        )

        await _answer(user, run.id, approved=True, reviewed_data=reviewed)
        await _wait_for(lambda: _ended(run.id), "the run to end")

    (email,) = await _execs_of(user, run.id, gated.step)
    error = str(email.output_data.get("error"))
    ran_with = "SMTP port 2 is not allowed" if edited else EMAIL_STEP_RAN
    assert ran_with in error, error
    await _assert_answered(email.node_exec_id, ReviewStatus.APPROVED)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_step_paused_before_the_change_waits_while_its_review_waits(
    server: SpinTestServer,
):
    """The email step paused for review before steps stopped pausing, and the
    review still waits. A stale delivery of the run, as an executor pod from
    before #15328 would take one, runs it again: the step must keep waiting
    for its answer and the run stay parked."""
    user = await create_test_user()
    async with _an_smtp_login(user) as login:
        original: list[dict[str, Any]] = []
        gated, run = await _paused_before_the_change(server, user, login, original)

        await AgentGraphExecution.prisma().update(
            where={"id": run.id}, data={"executionStatus": ExecutionStatus.QUEUED}
        )
        await _deliver(original)
        await _wait_for(lambda: _settled(run.id), "the late original to run the run")
        await _let_the_executor_catch_up(server, user, run.id)

    await _assert_waiting_for_review(user, run.id, gated.step)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_email_from_a_chat_is_sent_once_without_a_card(
    server: SpinTestServer,
):
    """Otto sends an email from a chat (auto mode off, its default): no card
    asks first. It goes out once, logged in with the user's SMTP login."""
    user = await create_test_user()
    scope = f"smtp://{SENT_EMAIL['config']['smtp_server']}:25"
    async with _an_smtp_login(user, scope=scope) as login:
        session = make_session(user_id=user.id)
        with _a_mail_server() as mail:
            sent = await RunBlockTool()._execute(
                user_id=user.id,
                session=session,
                block_id=SendEmailBlock().id,
                input_data=dict(SENT_EMAIL),
            )

    assert isinstance(sent, BlockOutputResponse), sent
    password = login.password.get_secret_value()
    assert mail.logins == [(login.username.get_secret_value(), password)]
    assert mail.sent == [SENT_EMAIL["to_email"]]
    assert not await PendingHumanReview.prisma().find_many(
        where={"chatSessionId": session.session_id}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_email_card_approved_before_the_change_is_sent_once(
    server: SpinTestServer,
):
    """A card for Otto's email, raised in a chat before steps stopped pausing,
    is approved now, and Otto resumes it with no input overrides. The stored
    payload has no login, since a chat adds the login when the call runs: the
    email goes out once, logged in with the user's SMTP login, and the
    approval is spent, so resuming again sends nothing."""
    user = await create_test_user()
    scope = f"smtp://{SENT_EMAIL['config']['smtp_server']}:25"
    async with _an_smtp_login(user, scope=scope) as login:
        session = make_session(user_id=user.id)
        review_id = await _chat_card_from_before_the_change(
            user, session.session_id, dict(SENT_EMAIL)
        )
        await process_all_reviews_for_execution(
            user.id, {review_id: (ReviewStatus.APPROVED, None, None)}
        )

        with _a_mail_server() as mail:
            resume = ResumeCapabilityTool()
            sent = await resume._execute(user.id, session, review_id=review_id)
            again = await resume._execute(user.id, session, review_id=review_id)

    assert isinstance(sent, BlockOutputResponse), sent
    password = login.password.get_secret_value()
    assert mail.logins == [(login.username.get_secret_value(), password)]
    assert mail.sent == [SENT_EMAIL["to_email"]]
    assert isinstance(again, ErrorResponse) and "already executed" in again.message
    assert not await PendingHumanReview.prisma().find_unique(
        where={"nodeExecId": review_id}
    )


class _Gated(BaseModel):
    """A workflow with a step that waits for a review, and what to look at."""

    workflow: graph.Graph
    inputs: dict[str, Any]
    # The node the review is asked on, and the step that must not run without
    # the user's yes: the step after a human-in-the-loop node, or the step
    # that paused for its own review.
    reviewed: str
    step: str


async def _review_workflow(server: SpinTestServer, user: User) -> _Gated:
    test_graph = await _create_graph(server, _graph_with_a_review(), user)
    return _Gated(
        workflow=test_graph,
        inputs={"value": "draft"},
        reviewed=_node_of(test_graph, HumanInTheLoopBlock),
        step=_node_of(test_graph, StoreValueBlock),
    )


async def _email_workflow(
    server: SpinTestServer, user: User, login: UserPasswordCredentials
) -> _Gated:
    """A subject input, then an email step sending it."""
    nodes = [
        graph.Node(block_id=AgentInputBlock().id, input_default={"name": "subject"}),
        graph.Node(
            block_id=SendEmailBlock().id,
            input_default={
                "to_email": EMAIL["to_email"],
                "body": EMAIL["body"],
                "config": EMAIL["config"],
                "credentials": _credentials_input(login),
            },
        ),
    ]
    links = [
        graph.Link(
            source_id=nodes[0].id,
            sink_id=nodes[1].id,
            source_name="result",
            sink_name="subject",
        )
    ]
    test_graph = await _create_graph(
        server,
        graph.Graph(
            name="EmailGraph", description="Send an email", nodes=nodes, links=links
        ),
        user,
    )
    email = _node_of(test_graph, SendEmailBlock)
    return _Gated(
        workflow=test_graph,
        inputs={"subject": EMAIL["subject"]},
        reviewed=email,
        step=email,
    )


async def _paused_before_the_change(
    server: SpinTestServer,
    user: User,
    login: UserPasswordCredentials,
    original: list[dict[str, Any]],
) -> tuple[_Gated, execution.GraphExecutionMeta]:
    """A run whose email step paused for its own review, as steps did before
    they stopped pausing: the step's row and the run are in REVIEW, and the
    review waits. Nothing pauses that way now, so the pause is written the way
    it was; the run's own first delivery is kept in ``original``."""
    email_node = graph.Node(
        block_id=SendEmailBlock().id,
        input_default={**EMAIL, "credentials": _credentials_input(login)},
    )
    test_graph = await _create_graph(
        server,
        graph.Graph(
            name="PausedEmailGraph",
            description="Send an email",
            nodes=[email_node],
            links=[],
        ),
        user,
    )
    email = _node_of(test_graph, SendEmailBlock)
    run = await _start_with_delivery_held(server, user, test_graph, {}, original)

    (step,) = await _execs_of(user, run.id, email)
    await AgentNodeExecution.prisma().update(
        where={"id": step.node_exec_id},
        data={"executionStatus": ExecutionStatus.REVIEW},
    )
    await get_or_create_human_review(
        user_id=user.id,
        node_exec_id=step.node_exec_id,
        input_data=step.input_data,
        message=SendEmailBlock().name,
        editable=True,
        graph_exec_id=run.id,
        graph_id=test_graph.id,
        graph_version=test_graph.version,
    )
    await AgentGraphExecution.prisma().update(
        where={"id": run.id}, data={"executionStatus": ExecutionStatus.REVIEW}
    )
    gated = _Gated(workflow=test_graph, inputs={}, reviewed=email, step=email)
    return gated, run


async def _chat_card_from_before_the_change(
    user: User, session_id: str, input_data: dict[str, Any]
) -> str:
    """The card a chat raised for a direct block call before steps stopped
    pausing, written the way it was; returns its review id."""
    block = SendEmailBlock()
    review_id = (
        f"{COPILOT_NODE_PREFIX}{block.id}"
        f"{COPILOT_NODE_EXEC_ID_SEPARATOR}{uuid.uuid4().hex[:8]}"
    )
    await get_or_create_human_review(
        user_id=user.id,
        node_exec_id=review_id,
        input_data=input_data,
        message=block.name,
        editable=True,
        chat_session_id=session_id,
    )
    return review_id


async def _store_settings(
    user: User, test_graph: graph.Graph, settings: dict[str, Any]
) -> None:
    """Write the library entry's settings as stored, keys the model no longer
    reads included."""
    library_agent = await get_library_agent_by_graph_id(user.id, test_graph.id)
    assert library_agent
    await LibraryAgent.prisma().update(
        where={"id": library_agent.id}, data={"settings": SafeJson(settings)}
    )


def _credentials_input(login: UserPasswordCredentials) -> dict[str, Any]:
    return {
        "id": login.id,
        "provider": login.provider,
        "type": login.type,
        "title": login.title,
    }


def _graph_reviewing_each_item() -> graph.Graph:
    nodes = [
        graph.Node(block_id=AgentInputBlock().id, input_default={"name": "items"}),
        graph.Node(block_id=StepThroughItemsBlock().id),
        graph.Node(
            block_id=HumanInTheLoopBlock().id, input_default={"name": "Send it?"}
        ),
        graph.Node(block_id=StoreValueBlock().id),
    ]
    links = [
        graph.Link(
            source_id=nodes[0].id,
            sink_id=nodes[1].id,
            source_name="result",
            sink_name="items",
        ),
        graph.Link(
            source_id=nodes[1].id,
            sink_id=nodes[2].id,
            source_name="item",
            sink_name="data",
        ),
        graph.Link(
            source_id=nodes[2].id,
            sink_id=nodes[3].id,
            source_name="approved_data",
            sink_name="input",
        ),
    ]
    return graph.Graph(
        name="EachItemReviewGraph",
        description="Input, each item reviewed, store",
        nodes=nodes,
        links=links,
    )


@asynccontextmanager
async def _an_smtp_login(
    user: User, scope: str | None = None
) -> AsyncIterator[UserPasswordCredentials]:
    """An SMTP login the user holds for the test only. It never reaches a
    real server: the email step refuses port 1 before connecting anywhere,
    and a chat's send goes to _a_mail_server."""
    login = UserPasswordCredentials(
        id=str(uuid.uuid4()),
        provider="smtp",
        username=SecretStr("sender@example.com"),
        password=SecretStr("not-a-real-password"),
        title="SMTP",
        scope=scope,
    )
    store = IntegrationCredentialsStore()
    await store.add_creds(user.id, login)
    try:
        yield login
    finally:
        await store.delete_creds_by_id(user.id, login.id)


class _MailServer(BaseModel):
    """What reached the mail server: logins, and each message's recipient."""

    logins: list[tuple[str, str]] = []
    sent: list[str] = []


@contextmanager
def _a_mail_server() -> Iterator[_MailServer]:
    """The mail server at the network edge, in this process: the email step
    and its login run for real, and only the SMTP connection and the server
    name's lookup are stood in for."""
    mail = _MailServer()

    class _Connection:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def starttls(self, **_kwargs):
            pass

        def login(self, username: str, password: str):
            mail.logins.append((username, password))

        def sendmail(self, _sender: str, to: str, _message: str):
            mail.sent.append(to)

    with (
        patch(
            "backend.blocks.email_block.resolve_and_check_blocked",
            AsyncMock(return_value=["203.0.113.10"]),
        ),
        patch("backend.blocks.email_block.PinnedSMTP", _Connection),
    ):
        yield mail


async def _start(server: SpinTestServer, user: User, gated: _Gated):
    return await server.agent_server.test_execute_graph(
        user_id=user.id,
        graph_id=gated.workflow.id,
        graph_version=gated.workflow.version,
        node_input=gated.inputs,
    )


async def _answer(
    user: User, graph_exec_id: str, *, approved: bool, reviewed_data: Any = None
) -> str:
    """Answer the run's one review through the review service, as the
    review routes do; returns the step's id."""
    (review,) = await get_pending_reviews_for_execution(graph_exec_id, user.id)
    await process_reviews(
        user.id,
        [
            ReviewItem(
                node_exec_id=review.node_exec_id,
                approved=approved,
                message=None if approved else REJECTION,
                reviewed_data=reviewed_data,
            )
        ],
    )
    return review.node_exec_id


@contextmanager
def _publishing_held(held: list[dict[str, Any]]) -> Iterator[None]:
    """Keep what the run's resume publishes in ``held`` instead of the queue."""
    queue = MagicMock(publish_message=AsyncMock(side_effect=lambda **m: held.append(m)))
    with patch(
        "backend.executor.utils.get_async_execution_queue",
        new=AsyncMock(return_value=queue),
    ):
        yield


async def _ended(graph_exec_id: str) -> bool:
    for status in (
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
        ExecutionStatus.TERMINATED,
    ):
        if await _row_in(graph_exec_id, status):
            return True
    return False


async def _settled(graph_exec_id: str) -> bool:
    """The run ended or stopped for review again."""
    return bool(await _row_in(graph_exec_id, ExecutionStatus.REVIEW)) or await _ended(
        graph_exec_id
    )


async def _execs_of(user: User, graph_exec_id: str, node_id: str):
    return [
        ne for ne in await _node_execs(user, graph_exec_id) if ne.node_id == node_id
    ]


async def _assert_stopped_by_the_rejection(
    user: User, graph_exec_id: str, gated: _Gated, review: str
) -> None:
    """The step behind the rejected review never ran, the reviewed node took
    the rejection, and the review still holds the user's answer."""
    reviewed = await _execs_of(user, graph_exec_id, gated.reviewed)
    if gated.reviewed == gated.step:
        (email,) = reviewed
        error = str(email.output_data.get("error"))
        assert email.status == ExecutionStatus.FAILED
        assert REJECTION in error and EMAIL_STEP_RAN not in error, error
    else:
        (asked,) = reviewed
        assert "rejected_data" in asked.output_data, asked.output_data
        assert "approved_data" not in asked.output_data, asked.output_data
        ran = [
            ne.status
            for ne in await _execs_of(user, graph_exec_id, gated.step)
            if ne.status == ExecutionStatus.COMPLETED
        ]
        assert not ran, "the step behind the rejected review ran"
    await _assert_answered(review, ReviewStatus.REJECTED)


async def _assert_answered(node_exec_id: str, status: ReviewStatus) -> None:
    stored = await PendingHumanReview.prisma().find_unique(
        where={"nodeExecId": node_exec_id}
    )
    assert stored and stored.status == status
    if status == ReviewStatus.REJECTED:
        assert stored.reviewMessage == REJECTION
