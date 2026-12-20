"""The collection tool against a real Postgres: what Otto or an expert writes
over a person's edit is held, and every change it makes, with the chat it came from."""

import uuid
from unittest.mock import AsyncMock

import pytest
from prisma.models import CollectionRowChange

from backend.copilot.context import set_turn_unattended
from backend.copilot.tools import collections_tool
from backend.copilot.tools._test_data import _ensure_db_connected, make_session
from backend.copilot.tools.base import GATE_APPROVED
from backend.copilot.tools.models import ErrorResponse
from backend.data.collections import db, rule_store
from backend.data.collections.model import (
    OTTO,
    OWNER,
    FieldSpec,
    FieldType,
    expert_writer,
    workflow_writer,
)
from backend.data.collections.rule_model import RuleSpec, RuleWorkflow
from backend.data.user import get_or_create_user
from backend.util.test import join_org

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
async def user_id() -> str:
    await _ensure_db_connected()
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"tool-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    await join_org(user.id, ORG)
    return user.id


@pytest.fixture
async def ledger(user_id: str) -> str:
    created = await db.create_collection(
        user_id,
        "Invoices",
        [
            FieldSpec(name="invoice", type=FieldType.TEXT),
            FieldSpec(name="amount", type=FieldType.NUMBER),
        ],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": "INV-7", "amount": 3400}],
        writer=OTTO,
        organization_id=ORG,
    )
    row = await db.get_row(user_id, created.id, key="INV-7", organization_id=ORG)
    assert row is not None
    await db.edit_row(
        user_id,
        created.id,
        row.id,
        {"amount": 340},
        based_on=row.revision,
        organization_id=ORG,
    )
    return created.id


@pytest.fixture(autouse=True)
def collections_on(monkeypatch: pytest.MonkeyPatch) -> None:
    async def enabled(*_args: object, **_kwargs: object) -> bool:
        return True

    monkeypatch.setattr(collections_tool, "is_feature_enabled", enabled)


@pytest.mark.parametrize("expert_id", [None, "expert-ledger"])
@pytest.mark.parametrize(
    "args",
    [
        {"action": "update", "key": "INV-7", "values": {"amount": 3700}},
        {
            "action": "add",
            "rows": [{"invoice": "INV-7", "amount": 3700}],
            "match_on_key": True,
        },
    ],
)
async def test_a_value_the_tool_holds_names_the_chat_that_wrote_it(
    user_id: str, ledger: str, expert_id: str | None, args: dict
):
    session = make_session(
        user_id, guide_read=False, library_check=False, expert_id=expert_id
    )
    session.organization_id = ORG

    await collections_tool.CollectionTool()._execute(
        user_id, session, collection="Invoices", **args
    )

    held = await db.get_row(user_id, ledger, key="INV-7", organization_id=ORG)
    assert held is not None and held.pending == {"amount": 3700}
    where = held.pending_from["amount"]
    writer = expert_writer(expert_id) if expert_id else OTTO
    assert (where.writer, where.session_id, where.run_id) == (
        writer,
        session.session_id,
        None,
    )
    newest = (await db.row_history(user_id, ledger, held.id, organization_id=ORG))[0]
    assert (newest.kind, newest.session_id) == ("held", session.session_id)


async def test_a_row_the_tool_deletes_records_the_chat(user_id: str, ledger: str):
    session = make_session(user_id, guide_read=False, library_check=False)
    session.organization_id = ORG
    row = await db.get_row(user_id, ledger, key="INV-7", organization_id=ORG)
    assert row is not None

    await collections_tool.CollectionTool()._execute(
        user_id,
        session,
        action="delete_rows",
        collection="Invoices",
        row_ids=[row.id],
    )

    (deleted,) = await CollectionRowChange.prisma().find_many(
        where={"collectionId": ledger, "kind": "deleted"}
    )
    assert (deleted.writer, deleted.sessionId) == (OTTO, session.session_id)


async def test_a_turn_nobody_watches_cannot_set_a_rule(
    user_id: str, ledger: str, monkeypatch: pytest.MonkeyPatch
):
    """A rule is paid work that runs unattended: it is set where the user can
    refuse it, as a schedule or a trigger is."""
    session = make_session(user_id, guide_read=False, library_check=False)
    session.organization_id = ORG
    monkeypatch.setattr(
        collections_tool, "rule_workflow", AsyncMock(return_value=CHASE)
    )
    rule = {"name": "Chase", "event": "row_added", "workflow": CHASE.library_agent_id}
    call = {"action": "set_rule", "collection": "Invoices", "rule": rule}
    tool = collections_tool.CollectionTool()

    set_turn_unattended(session, scheduled=True)
    try:
        refused = await tool._execute(user_id, session, **call)
    finally:
        set_turn_unattended(session, scheduled=False)
    assert isinstance(refused, ErrorResponse) and refused.error == "refused"
    assert refused.message == collections_tool._UNATTENDED_RULE
    assert await rule_store.list_rules(user_id, ledger, organization_id=ORG) == []

    # As the tool is called once the user approved the rule's card.
    await tool._execute(user_id, session, **call, **{GATE_APPROVED: True})
    assert [
        r.name
        for r in await rule_store.list_rules(user_id, ledger, organization_id=ORG)
    ] == ["Chase"]


async def test_a_rule_declares_the_names_and_values_the_owner_did_not_give(
    user_id: str, ledger: str
):
    session = make_session(user_id, guide_read=False, library_check=False)
    session.organization_id = ORG
    # A workflow named "stage" and wrote its value; the owner named "invoice".
    await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": "INV-8", "stage": "Chase"}],
        writer=workflow_writer("graph-intake"),
        organization_id=ORG,
    )
    spec = RuleSpec(
        name="Chase",
        event="field_set_to",
        field="stage",
        value="Chase",
        workflow=CHASE.library_agent_id,
        inputs={"invoice": "invoice", "stage": "stage"},
    )
    await rule_store.set_rule(user_id, "Invoices", spec, CHASE, organization_id=ORG)

    listed = await collections_tool.CollectionTool()._execute(
        user_id, session, action="rules", collection="Invoices"
    )

    assert listed.outside == (["stage", "stage"], "Chase")


CHASE = RuleWorkflow(
    library_agent_id="workflow-chase",
    name="Chase invoice",
    input_names=["invoice", "stage"],
    required_inputs=[],
)
