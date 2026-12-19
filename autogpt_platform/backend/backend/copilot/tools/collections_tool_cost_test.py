"""What a collection rule would cost, as the collection tool gives it to Otto and
puts it on the approval card for setting the rule."""

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from backend.copilot.gate.review import review_payload
from backend.copilot.model import ChatMessage
from backend.copilot.tools import collections_tool
from backend.copilot.tools._test_data import make_session
from backend.copilot.tools.base import GATE_APPROVED
from backend.copilot.tools.collection_rule_prep import AccountsMissing
from backend.data.collections.model import CollectionError
from backend.data.collections.rule_cost import RuleEstimate
from backend.data.collections.rule_model import CollectionRuleInfo, RuleWorkflow
from backend.data.collections.tenancy import Tenancy

pytestmark = pytest.mark.asyncio(loop_scope="session")

ESTIMATE = RuleEstimate(
    run_cents=5,
    run_basis="runs",
    runs_averaged=12,
    runs_per_day=10,
    volume_basis="stated",
    month_cents=1500,
    cap_runs_per_day=500,
    cap_month_cents=75_000,
)
SET_RULE = {
    "action": "set_rule",
    "collection": "Deals",
    "rule": {"name": "Welcome", "event": "row_added", "workflow": "la-1"},
    "runs_per_day": 10,
}


class _Rules:
    def __init__(self, estimate: RuleEstimate | Exception):
        self.estimate = estimate
        self.asked: list[tuple[str, float | None]] = []
        self.set: list[str] = []

    async def set_rule(
        self,
        user_id: str,
        collection: str,
        spec: Any,
        workflow: Any,
        *,
        organization_id: str,
    ) -> CollectionRuleInfo:
        self.set.append(spec.name)
        return CollectionRuleInfo(
            id="rule-1",
            collection_id="col-1",
            name=spec.name,
            event=spec.event,
            library_agent_id=spec.workflow,
            workflow_name="Send welcome pack",
            inputs={},
            enabled=True,
            hourly_cap=60,
            daily_cap=500,
            updated_at=datetime.now(UTC),
        )

    async def estimate_rule(
        self,
        user_id: str,
        collection: str,
        spec: Any,
        workflow: Any,
        per_day: Any,
        *,
        organization_id: str,
    ) -> RuleEstimate:
        self.asked.append((collection, per_day))
        if isinstance(self.estimate, Exception):
            raise self.estimate
        return self.estimate


@pytest.fixture(autouse=True)
def collections_on(monkeypatch: pytest.MonkeyPatch) -> None:
    async def enabled(*_args: object, **_kwargs: object) -> bool:
        return True

    async def workflow(
        _user_id: str, library_agent_id: str, *_chat: str | None, **_org: str
    ) -> RuleWorkflow:
        return RuleWorkflow(
            library_agent_id=library_agent_id,
            name="Send welcome pack",
            input_names=[],
            required_inputs=[],
        )

    async def tenancy(*_args: object) -> Tenancy:
        return Tenancy(organization_id="org-cost-test")

    monkeypatch.setattr(collections_tool, "is_feature_enabled", enabled)
    monkeypatch.setattr(collections_tool, "rule_workflow", workflow)
    monkeypatch.setattr(collections_tool, "acting_tenancy", tenancy)


async def test_setting_a_rule_shows_its_cost_on_the_card_whatever_the_model_passed(
    monkeypatch: pytest.MonkeyPatch,
):
    rules = _Rules(ESTIMATE)
    monkeypatch.setattr(collections_tool, "collection_rules_db", lambda: rules)

    bound = await collections_tool.CollectionTool().bind_args(
        "user-1", make_session("user-1"), {**SET_RULE, "cost": "Free"}
    )

    assert rules.asked == [("Deals", 10.0)]
    assert bound["cost"] == ESTIMATE.describe()
    card = review_payload("collection", bound)
    assert card["arguments"]["cost"] == ESTIMATE.describe()
    assert {"key": "cost", "label": "Cost", "format": None} in card["fields"]


async def test_a_rule_whose_cost_cant_be_worked_out_carries_none_the_model_made_up(
    monkeypatch: pytest.MonkeyPatch,
):
    rules = _Rules(CollectionError("No collection named 'Deals'"))
    monkeypatch.setattr(collections_tool, "collection_rules_db", lambda: rules)

    bound = await collections_tool.CollectionTool().bind_args(
        "user-1", make_session("user-1"), {**SET_RULE, "cost": "Free"}
    )

    assert "cost" not in bound


async def test_a_rules_cost_is_worked_out_for_the_workflow_set_rule_would_take(
    monkeypatch: pytest.MonkeyPatch,
):
    asked: list[tuple[str | None, ...]] = []

    async def workflow(
        _user_id: str, agent_id: str, *chat: str | None, organization_id: str
    ):
        asked.append((*chat, organization_id))
        raise AccountsMissing("Gmail isn't connected", "Send welcome pack", None, {})  # type: ignore[arg-type]

    async def card(_user_id: str, *_args: object) -> str:
        return "the accounts card"

    monkeypatch.setattr(
        collections_tool, "collection_rules_db", lambda: _Rules(ESTIMATE)
    )
    monkeypatch.setattr(collections_tool, "rule_workflow", workflow)
    monkeypatch.setattr(collections_tool, "accounts_card", card)
    session = make_session("user-1", expert_id="expert-1")

    shown = await collections_tool.CollectionTool()._execute(
        "user-1", session, **{**SET_RULE, "action": "estimate_rule"}
    )

    assert shown == "the accounts card"
    assert asked == [("expert-1", session.session_id, "org-cost-test")]


async def test_otto_is_told_to_ask_how_often_when_the_rate_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
):
    unknown = ESTIMATE.model_copy(update={"runs_per_day": None, "month_cents": None})
    monkeypatch.setattr(
        collections_tool, "collection_rules_db", lambda: _Rules(unknown)
    )
    args = {k: v for k, v in SET_RULE.items() if k != "runs_per_day"}

    result = await collections_tool.CollectionTool()._execute(
        "user-1", make_session("user-1"), **{**args, "action": "estimate_rule"}
    )

    assert result.message == (
        f"{unknown.describe()} Ask the user how many times a day they expect it to "
        "run, then estimate again with runs_per_day."
    )


@pytest.mark.parametrize("runs_per_day", [0, -2, True, "10", 10_001])
async def test_a_rate_that_isnt_a_number_of_runs_a_day_is_refused(
    monkeypatch: pytest.MonkeyPatch, runs_per_day: object
):
    rules = _Rules(ESTIMATE)
    monkeypatch.setattr(collections_tool, "collection_rules_db", lambda: rules)

    result = await collections_tool.CollectionTool()._execute(
        "user-1",
        make_session("user-1"),
        **{**SET_RULE, "action": "estimate_rule", "runs_per_day": runs_per_day},
    )

    assert result.message.startswith("runs_per_day is a number of runs a day")
    assert rules.asked == []


@pytest.mark.parametrize(
    "answered, approved, estimated, sets",
    [
        (False, False, {}, False),
        (True, False, {}, True),
        (True, False, {"workflow": "la-2"}, False),
        (True, False, {"runs_per_day": None}, False),
        # Quoted under a $5.00 limit, so it doesn't cover the rule without one.
        (True, False, {"monthly_cap_cents": 500}, False),
        (False, True, {}, True),
    ],
)
async def test_a_rule_is_set_only_once_the_user_has_seen_what_it_costs(
    monkeypatch: pytest.MonkeyPatch,
    answered: bool,
    approved: bool,
    estimated: dict,
    sets: bool,
):
    rules = _Rules(ESTIMATE)
    monkeypatch.setattr(collections_tool, "collection_rules_db", lambda: rules)
    session = make_session("user-1")
    session.messages += [
        ChatMessage(role="user", content="When a deal is added, send the pack."),
        _estimated(_differing(SET_RULE, estimated)),
        ChatMessage(role="assistant", content="About $15.00 a month. Set it?"),
    ]
    if answered:
        session.messages.append(ChatMessage(role="user", content="Yes."))
    approval = {GATE_APPROVED: True} if approved else {}

    result = await collections_tool.CollectionTool()._execute(
        "user-1", session, **SET_RULE, **approval
    )

    assert rules.set == (["Welcome"] if sets else [])
    if not sets:
        assert result.message.startswith("Nothing was set. Tell the user what")


def _differing(args: dict, changes: dict) -> dict:
    """*args* with fields of the rule or the rate changed."""
    rule = {**args["rule"], **{k: v for k, v in changes.items() if k != "runs_per_day"}}
    rate = changes.get("runs_per_day", args["runs_per_day"])
    return {**args, "rule": rule, "runs_per_day": rate}


def _estimated(args: dict) -> ChatMessage:
    """Otto's estimate_rule call for *args*, as a turn stores it."""
    called = {**args, "action": "estimate_rule"}
    return ChatMessage(
        role="assistant",
        tool_calls=[
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "collection", "arguments": json.dumps(called)},
            }
        ],
    )
