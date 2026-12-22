"""A workflow step Otto started, still waiting on its card in the starting chat,
against Postgres, Redis and the real review route.

Steps no longer pause for a review, so the gate opens no new step card; the
cards opened before that still have to work. Each test parks a step the way
the gate did (the step's review row, its status REVIEW and its card in the
chat) and answers it; only the queue publish of the resume is captured, so
everything a card answer touches is what ships.
"""

import uuid
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import RequestContext, get_request_context
from prisma.enums import AgentExecutionStatus, ReviewStatus
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    AgentNode,
    AgentNodeExecution,
    User,
)

from backend.api.rest_api import app
from backend.blocks.discord.bot_blocks import SendDiscordMessageBlock
from backend.copilot.constants import step_card_id
from backend.copilot.gate import chat_rules, check_action, held
from backend.copilot.gate import review as review_store
from backend.copilot.gate.classifier import Judgement
from backend.copilot.gate.subject import block_subject
from backend.copilot.model import (
    ChatSession,
    get_chat_session,
    update_session_autopilot_mode,
    upsert_chat_session,
)
from backend.copilot.tools.run_capability import RunCapabilityTool
from backend.data.execution import ExecutionContext
from backend.data.human_review import (
    cancel_pending_reviews_for_execution,
    get_or_create_human_review,
    get_pending_reviews_for_user,
    get_reviews_by_node_exec_ids,
    has_pending_reviews_for_graph_exec,
)
from backend.data.redis_client import get_redis_async
from backend.data.tenancy import tenancy_for_new_row
from backend.util.exceptions import BlockExecutionError
from backend.util.feature_flag import Flag

_SERVICE = "backend.api.features.graph_executions.review.service"
_BLOCK = SendDiscordMessageBlock()
_INPUT = {"channel_name": "general", "message_content": "The digest is out"}
_KEY = f"block:{_BLOCK.id}"
_WORKFLOW = "Morning digest"
pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def client(
    server, mock_jwt_user, setup_test_user
) -> AsyncGenerator[httpx.AsyncClient, None]:
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    # The runs and chats here are stored in the user's personal org and its
    # default team, where the web app acts with organizations off, and a
    # review is answered only from the organization and team its rows
    # belong to.
    organization_id, team_id = await tenancy_for_new_row(mock_jwt_user["user_id"], None)
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id=mock_jwt_user["user_id"],
        org_id=organization_id,
        team_id=team_id,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as http_client:
        yield http_client
    app.dependency_overrides.pop(get_jwt_payload, None)
    app.dependency_overrides.pop(get_request_context, None)


@pytest.fixture
def flags():
    """Auto mode on for this user."""
    values = {Flag.COPILOT_AUTO_MODE: True}

    async def read(flag, user_id, default=False):
        return values[flag]

    with patch("backend.copilot.gate.get_flag_variant", AsyncMock(side_effect=read)):
        yield values


@pytest.fixture
def resumed():
    with patch(f"{_SERVICE}.add_graph_execution", AsyncMock()) as add:
        yield add


class _Run:
    def __init__(self, user_id: str, chat_id: str | None) -> None:
        self.user_id = user_id
        self.graph_id = str(uuid.uuid4())
        self.node_id = str(uuid.uuid4())
        self.graph_exec_id = str(uuid.uuid4())
        self.node_exec_id = str(uuid.uuid4())
        self.chat_id = chat_id

    @property
    def card_id(self) -> str:
        return step_card_id(self.user_id, self.node_exec_id)

    async def create(
        self, status: AgentExecutionStatus = AgentExecutionStatus.REVIEW
    ) -> "_Run":
        # Where the user's new rows go: their personal org's default team.
        organization_id, team_id = await tenancy_for_new_row(self.user_id, None)
        await AgentGraph.prisma().create(
            data={
                "id": self.graph_id,
                "version": 1,
                "name": _WORKFLOW,
                "description": "",
                "userId": self.user_id,
                "isActive": True,
                "organizationId": organization_id,
                "teamId": team_id,
            }
        )
        await AgentNode.prisma().create(
            data={
                "id": self.node_id,
                "agentBlockId": _BLOCK.id,
                "agentGraphId": self.graph_id,
                "agentGraphVersion": 1,
            }
        )
        await AgentGraphExecution.prisma().create(
            data={
                "id": self.graph_exec_id,
                "agentGraphId": self.graph_id,
                "agentGraphVersion": 1,
                "userId": self.user_id,
                "executionStatus": status,
                "triggerSource": "copilot",
                "triggerRef": self.chat_id,
                "organizationId": organization_id,
                "teamId": team_id,
            }
        )
        await AgentNodeExecution.prisma().create(
            data={
                "id": self.node_exec_id,
                "agentGraphExecutionId": self.graph_exec_id,
                "agentNodeId": self.node_id,
                "executionStatus": AgentExecutionStatus.RUNNING,
            }
        )
        return self

    async def next_step(self) -> "_Run":
        """A later step of the same block in this run."""
        self.node_exec_id = str(uuid.uuid4())
        await AgentNodeExecution.prisma().create(
            data={
                "id": self.node_exec_id,
                "agentGraphExecutionId": self.graph_exec_id,
                "agentNodeId": self.node_id,
                "executionStatus": AgentExecutionStatus.RUNNING,
            }
        )
        return self

    async def park(self, chat: ChatSession) -> None:
        """The step as the gate left it before steps stopped pausing: its own
        review row, waiting and unalerted, its status REVIEW, and the gate's
        card in the chat pointing at the row."""
        assert (
            await get_or_create_human_review(
                user_id=self.user_id,
                node_exec_id=self.node_exec_id,
                input_data=_INPUT,
                message=_BLOCK.name,
                editable=True,
                graph_exec_id=self.graph_exec_id,
                graph_id=self.graph_id,
                graph_version=1,
                alert=False,
            )
            is None
        )
        await AgentNodeExecution.prisma().update(
            where={"id": self.node_exec_id},
            data={"executionStatus": AgentExecutionStatus.REVIEW},
        )
        payload = review_store.review_payload(
            "workflow_step",
            {"input": _INPUT},
            block_subject(_BLOCK, _INPUT, priced=False),
            reason=f"A step of {_WORKFLOW}, which reaches outside the platform.",
            reason_kind="subject",
            mode="ask_first",
            turn=review_store.turn_of(chat),
            workflow=review_store.WorkflowStep(
                graph_exec_id=self.graph_exec_id,
                node_exec_id=self.node_exec_id,
                graph_id=self.graph_id,
                graph_version=1,
                name=_WORKFLOW,
            ),
        )
        assert await review_store.open_review_row(
            self.card_id,
            self.user_id,
            chat,
            payload,
            review_store.payload_headline(payload),
        )

    async def step(self) -> tuple[bool, dict]:
        """The step dispatched again from REVIEW when its run resumes, as the
        executor reaches it."""
        ctx = ExecutionContext(
            user_id=self.user_id,
            graph_id=self.graph_id,
            graph_exec_id=self.graph_exec_id,
            graph_version=1,
        )
        return await _BLOCK.is_block_exec_need_review(
            _INPUT,
            user_id=self.user_id,
            node_id=self.node_id,
            node_exec_id=self.node_exec_id,
            graph_exec_id=self.graph_exec_id,
            graph_id=self.graph_id,
            graph_version=1,
            execution_context=ctx,
            resumed_from_review=True,
        )

    async def row(self, node_exec_id: str | None = None):
        node_exec_id = node_exec_id or self.node_exec_id
        rows = await get_reviews_by_node_exec_ids([node_exec_id], self.user_id)
        return rows.get(node_exec_id)

    async def card(self):
        return await self.row(self.card_id)


async def _chat(user_id: str) -> ChatSession:
    session = await upsert_chat_session(ChatSession.new(user_id=user_id, dry_run=False))
    await update_session_autopilot_mode(session.session_id, user_id, "ask_first")
    reloaded = await get_chat_session(session.session_id, user_id)
    assert reloaded is not None
    return reloaded


async def _parked(
    user_id: str, status: AgentExecutionStatus = AgentExecutionStatus.REVIEW
) -> tuple[ChatSession, _Run]:
    chat = await _chat(user_id)
    run = await _Run(user_id, chat.session_id).create(status=status)
    await run.park(chat)
    return chat, run


async def _answer(client: httpx.AsyncClient, node_exec_id: str, approved: bool):
    response = await client.post(
        "/api/review/action",
        json={"reviews": [{"node_exec_id": node_exec_id, "approved": approved}]},
    )
    assert response.status_code == 200, response.text


async def test_a_waiting_step_card_answers_its_step_and_resumes_the_run(
    setup_test_user, test_user_id, flags, client, resumed
):
    chat, run = await _parked(test_user_id)
    # One decision, one item on Home: the card.
    home = {r.node_exec_id for r in await get_pending_reviews_for_user(test_user_id)}
    assert run.card_id in home and run.node_exec_id not in home

    await _answer(client, run.card_id, approved=True)

    row = await run.row()
    assert row is not None and row.status == ReviewStatus.APPROVED
    assert await run.card() is None
    assert resumed.await_args.kwargs["graph_exec_id"] == run.graph_exec_id
    # The card finished through the run's resume, not as a held call.
    assert await held._held(chat.session_id) == {}
    assert await run.step() == (False, _INPUT)


async def test_a_card_declined_in_chat_rejects_the_step_and_asks_from_now_on(
    setup_test_user, test_user_id, flags, client, resumed
):
    chat, run = await _parked(test_user_id)

    await _answer(client, run.card_id, approved=False)

    row = await run.row()
    assert row is not None and row.status == ReviewStatus.REJECTED
    resumed.assert_awaited_once()
    rule = await chat_rules.rule_for(
        chat.session_id, f"block:{_BLOCK.id}", test_user_id, None
    )
    assert rule is not None and rule.rule == "ask"
    with pytest.raises(BlockExecutionError):
        await run.step()


async def test_a_page_of_home_stays_full_while_steps_wait_on_their_cards(server, flags):
    """A client that stops at a short page would never see the later cards."""
    user_id = str(uuid.uuid4())
    await User.prisma().create(data={"id": user_id, "email": f"{user_id}@example.com"})
    chat = await _chat(user_id)
    run = await _Run(user_id, chat.session_id).create()
    cards = []
    for _ in range(3):
        await run.park(chat)
        cards.append(run.card_id)
        await run.next_step()

    pages = [
        [
            review.node_exec_id
            for review in await get_pending_reviews_for_user(user_id, page, 2)
        ]
        for page in (1, 2, 3)
    ]

    assert [len(page) for page in pages] == [2, 1, 0]
    assert sorted(sum(pages, [])) == sorted(cards)


async def test_a_step_answered_on_the_run_page_closes_its_card(
    setup_test_user, test_user_id, flags, client, resumed
):
    _, run = await _parked(test_user_id)

    await _answer(client, run.node_exec_id, approved=True)

    assert await run.card() is None
    resumed.assert_awaited_once()


async def test_a_stopped_run_closes_its_steps_cards(
    setup_test_user, test_user_id, flags
):
    _, run = await _parked(test_user_id)

    await cancel_pending_reviews_for_execution(run.graph_exec_id, test_user_id)

    assert await run.card() is None


@pytest_asyncio.fixture(loop_scope="session")
async def wider_rules_cleared(test_user_id):
    """A wider rule outlives its test and would let every later call run."""
    keys = [
        chat_rules._scoped_key(scope, test_user_id, None, _KEY)
        for scope in ("expert", "team")
    ]
    redis = await get_redis_async()
    await redis.delete(*keys)
    yield
    await redis.delete(*keys)


@pytest.mark.parametrize("scope", ["chat", "expert", "team"])
@pytest.mark.parametrize("rule", ["allow", "judge"])
async def test_a_rule_from_a_step_card_covers_later_direct_calls_of_its_block(
    setup_test_user,
    test_user_id,
    flags,
    client,
    resumed,
    wider_rules_cleared,
    rule,
    scope,
):
    """Answered like an action card: the rule lands on the block itself, so a
    later direct call of the block follows it within the rule's scope."""
    chat, run = await _parked(test_user_id)
    response = await client.post(
        "/api/review/action",
        json={
            "reviews": [
                {
                    "node_exec_id": run.card_id,
                    "approved": True,
                    "chat_rule": rule,
                    "chat_rule_scope": scope,
                }
            ]
        },
    )
    assert response.status_code == 200, response.text

    later_chat = chat if scope == "chat" else await _chat(test_user_id)
    args = {"id": _BLOCK.id, "input": _INPUT}

    async def subject_in(session: ChatSession):
        return await RunCapabilityTool().gate_subject(test_user_id, session, args)

    elsewhere = await _chat(test_user_id)
    supervise = AsyncMock(return_value=Judgement(allowed=True, reason="ok"))
    with patch("backend.copilot.gate.supervise", supervise):
        direct = await check_action(
            "run_capability",
            args,
            test_user_id,
            later_chat,
            subject_of=lambda: subject_in(later_chat),
        )
        outside = await check_action(
            "run_capability",
            args,
            test_user_id,
            elsewhere,
            subject_of=lambda: subject_in(elsewhere),
        )

    assert direct.allowed and direct.decided
    # Ask First asks for the block in a chat the rule does not reach, unjudged.
    assert outside.allowed is (scope != "chat")
    assert supervise.await_count == (
        (1 if scope == "chat" else 2) if rule == "judge" else 0
    )


async def test_a_card_answered_before_its_run_pauses_waits_until_it_has(
    setup_test_user, test_user_id, flags, client, resumed
):
    """While other steps still run, the run cannot be resumed: an answer the
    step took then would let the executor finish the pass with nothing waiting
    and mark the run complete, the step never run."""
    _, run = await _parked(test_user_id, status=AgentExecutionStatus.RUNNING)

    early = await client.post(
        "/api/review/action",
        json={"reviews": [{"node_exec_id": run.card_id, "approved": True}]},
    )

    assert early.status_code == 409, early.text
    row, card = await run.row(), await run.card()
    assert row is not None and row.status == ReviewStatus.WAITING
    assert card is not None and card.status == ReviewStatus.WAITING
    # The executor ends its pass in REVIEW only while a row still waits.
    assert await has_pending_reviews_for_graph_exec(run.graph_exec_id)
    resumed.assert_not_awaited()

    await AgentGraphExecution.prisma().update(
        where={"id": run.graph_exec_id},
        data={"executionStatus": AgentExecutionStatus.REVIEW},
    )
    await _answer(client, run.card_id, approved=True)

    row = await run.row()
    assert row is not None and row.status == ReviewStatus.APPROVED
    assert resumed.await_args.kwargs["graph_exec_id"] == run.graph_exec_id


async def test_an_answer_the_step_could_not_take_keeps_its_card_for_a_retry(
    setup_test_user, test_user_id, flags, client, resumed
):
    _, run = await _parked(test_user_id)

    with patch(
        "backend.data.human_review.process_all_reviews_for_execution",
        AsyncMock(side_effect=OSError("database unavailable")),
    ):
        failed = await client.post(
            "/api/review/action",
            json={"reviews": [{"node_exec_id": run.card_id, "approved": True}]},
        )

    assert failed.status_code == 503, failed.text
    # Back in the chat's queue, and still the one item Home shows.
    card = await run.card()
    assert card is not None and card.status == ReviewStatus.WAITING
    home = {r.node_exec_id for r in await get_pending_reviews_for_user(test_user_id)}
    assert run.card_id in home and run.node_exec_id not in home
    row = await run.row()
    assert row is not None and row.status == ReviewStatus.WAITING
    resumed.assert_not_awaited()

    await _answer(client, run.card_id, approved=True)

    row = await run.row()
    assert row is not None and row.status == ReviewStatus.APPROVED
    assert await run.card() is None
    resumed.assert_awaited_once()


@pytest.mark.parametrize(
    "ended", [AgentExecutionStatus.FAILED, AgentExecutionStatus.TERMINATED]
)
async def test_a_card_whose_run_has_ended_can_still_be_answered_and_goes(
    setup_test_user, test_user_id, flags, client, resumed, ended
):
    _, run = await _parked(test_user_id)
    await AgentGraphExecution.prisma().update(
        where={"id": run.graph_exec_id}, data={"executionStatus": ended}
    )

    await _answer(client, run.card_id, approved=False)

    assert await run.card() is None
    resumed.assert_not_awaited()


async def test_a_card_that_could_not_be_reopened_leaves_the_step_to_the_run_page(
    setup_test_user, test_user_id, flags, client, resumed
):
    """With both writes failing, the step's own row is the way back: Home lists
    it again, and answering it there closes the card."""
    _, run = await _parked(test_user_id)

    with (
        patch(
            "backend.data.human_review.process_all_reviews_for_execution",
            AsyncMock(side_effect=OSError("database unavailable")),
        ),
        patch(
            "backend.data.human_review.reopen_review",
            AsyncMock(side_effect=OSError("database unavailable")),
        ),
    ):
        failed = await client.post(
            "/api/review/action",
            json={"reviews": [{"node_exec_id": run.card_id, "approved": True}]},
        )

    assert failed.status_code == 503, failed.text
    home = {r.node_exec_id for r in await get_pending_reviews_for_user(test_user_id)}
    assert run.node_exec_id in home and run.card_id not in home

    await _answer(client, run.node_exec_id, approved=True)

    assert await run.card() is None
    resumed.assert_awaited_once()
