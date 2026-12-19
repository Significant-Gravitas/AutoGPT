"""Pages and collections live in the organization they were made in: another
organization never sees them, and a member who leaves leaves them with its owner."""

import uuid

import fastapi
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from fastapi.dependencies.models import Dependant
from httpx import ASGITransport, AsyncClient
from prisma.models import (
    AgentGraph,
    CollectionRule,
    LibraryAgent,
    Organization,
    OrgMember,
)

from backend.api.features.collections import routes
from backend.api.features.collections import routes as collection_routes
from backend.api.features.collections import rule_routes
from backend.api.features.orgs.db import get_user_default_team, remove_org_member
from backend.api.features.pages import db as pages_db
from backend.api.features.pages import routes as page_routes
from backend.api.features.pages.design import PageDesign
from backend.api.features.pages.sources import load_sources
from backend.api.rest_api import app as rest_app
from backend.blocks import collections as collection_blocks
from backend.copilot.constants import COPILOT_SESSION_PREFIX
from backend.copilot.model import create_chat_session
from backend.copilot.rate_limit import enforce_payment_paywall
from backend.copilot.tools import collections_tool
from backend.data.execution import ExecutionContext
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer, acting_in, join_org

from . import db, rule_store
from .handover import LEFT_RULE
from .model import OWNER, CollectionNotFoundError, FieldSpec, FieldType
from .rule_model import RuleSpec, RuleWorkflow
from .tenancy import acting_tenancy

pytestmark = pytest.mark.asyncio(loop_scope="session")

HARBOUR = "org-tenancy-harbour"
NORDKAI = "org-tenancy-nordkai"
INVOICE_NO = [FieldSpec(name="invoice_no", type=FieldType.TEXT)]


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    return await _user()


async def test_a_collection_is_found_only_in_the_organization_it_was_made_in(
    user_id: str,
):
    made = await db.create_collection(
        user_id, "Invoices", INVOICE_NO, organization_id=HARBOUR, writer=OWNER
    )

    elsewhere = await db.get_collection(user_id, made.id, organization_id=NORDKAI)
    listed = await db.list_collections(user_id, organization_id=NORDKAI)
    namesake = await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice_no": "INV-9"}],
        writer=OWNER,
        organization_id=NORDKAI,
    )

    assert elsewhere is None
    assert listed == []
    assert namesake.collection.id != made.id
    found = await db.get_collection(user_id, made.id, organization_id=HARBOUR)
    assert found is not None and found.row_count == 0


async def test_another_organizations_collection_answers_404_through_the_routes(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    made = await db.create_collection(
        user_id, "Invoices", INVOICE_NO, organization_id=HARBOUR, writer=OWNER
    )
    app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
    app.include_router(routes.router, prefix="/api")
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": user_id,
        "role": "user",
        "email": "priya@example.com",
    }

    async def enabled(*_args: object, **_kwargs: object) -> bool:
        return True

    monkeypatch.setattr(routes, "is_feature_enabled", enabled)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as http:
        app.dependency_overrides[get_request_context] = acting_in(NORDKAI)
        refused = await http.get(f"/api/collections/{made.id}")
        app.dependency_overrides[get_request_context] = acting_in(HARBOUR)
        allowed = await http.get(f"/api/collections/{made.id}")

    assert refused.status_code == 404
    assert allowed.status_code == 200


async def test_a_rule_refuses_a_workflow_from_another_of_its_creators_organizations(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    made = await db.create_collection(
        user_id, "Invoices", INVOICE_NO, organization_id=HARBOUR, writer=OWNER
    )
    await join_org(user_id, HARBOUR)
    await join_org(user_id, NORDKAI)
    workflow = await _workflow(user_id, organization_id=NORDKAI)
    app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
    app.include_router(rule_routes.router, prefix="/api")
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": user_id,
        "role": "user",
        "email": "priya@example.com",
    }
    app.dependency_overrides[get_request_context] = acting_in(HARBOUR)
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    monkeypatch.setattr(rule_routes, "is_feature_enabled", _enabled)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as http:
        refused = await http.post(
            f"/api/collections/{made.id}/rules",
            json={
                "name": "Welcome",
                "event": "row_added",
                "workflow": workflow.library_agent_id,
            },
        )

    assert refused.status_code == 400
    assert "is in another organization" in refused.json()["detail"]
    assert await CollectionRule.prisma().count(where={"collectionId": made.id}) == 0


async def test_a_page_is_found_only_in_the_organization_it_was_made_in(user_id: str):
    page = await pages_db.create_page(
        user_id, "Board", _design("Board"), organization_id=HARBOUR
    )

    assert await pages_db.get_page(user_id, page.id, organization_id=NORDKAI) is None
    assert await pages_db.list_pages(user_id, organization_id=NORDKAI) == []
    assert not await pages_db.delete_page(user_id, page.id, organization_id=NORDKAI)
    found = await pages_db.get_page(user_id, page.id, organization_id=HARBOUR)
    assert found is not None and found.organization_id == HARBOUR


@pytest.mark.parametrize(
    "filed_in, shown", [(HARBOUR, True), (None, True), (NORDKAI, False)]
)
async def test_a_page_shows_only_workflows_of_its_own_organization(
    user_id: str, filed_in: str | None, shown: bool
):
    workflow = await _workflow(user_id, organization_id=filed_in)
    design = PageDesign.model_validate(
        {
            "title": "Intake",
            "sections": [
                {"kind": "recent_runs", "workflow": workflow.library_agent_id}
            ],
        }
    )

    sources = await load_sources(user_id, design, organization_id=HARBOUR)

    assert (sources.workflows[workflow.library_agent_id] is not None) is shown


async def test_a_chat_acts_in_its_organization_only_while_its_user_is_a_member(
    user_id: str,
):
    personal, _ = await get_user_default_team(user_id)
    await join_org(user_id, HARBOUR)

    member = await acting_tenancy(user_id, HARBOUR, None)
    stranger = await acting_tenancy(user_id, NORDKAI, None)

    assert member.organization_id == HARBOUR
    assert stranger.organization_id == personal


async def test_a_workflow_run_reads_only_its_own_organizations_collections(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    made = await db.create_collection(
        user_id,
        "Invoices",
        INVOICE_NO,
        key_field="invoice_no",
        organization_id=HARBOUR,
        writer=OWNER,
    )
    await db.write_rows(
        user_id,
        made.id,
        [{"invoice_no": "INV-1"}],
        writer=OWNER,
        organization_id=HARBOUR,
    )
    await join_org(user_id, HARBOUR)
    await join_org(user_id, NORDKAI)
    monkeypatch.setattr(collection_blocks, "is_feature_enabled", _enabled)
    block = collection_blocks.GetCollectionRowBlock()
    data = block.Input(collection="Invoices", key="INV-1")

    async def run_in(organization_id: str) -> list[tuple[str, object]]:
        return [
            output
            async for output in block.run(
                data,
                user_id=user_id,
                graph_id=f"{COPILOT_SESSION_PREFIX}tenancy",
                execution_context=ExecutionContext(
                    user_id=user_id, organization_id=organization_id
                ),
            )
        ]

    with pytest.raises(CollectionNotFoundError):
        await run_in(NORDKAI)
    assert [name for name, _ in await run_in(HARBOUR)] == ["row"]


async def test_otto_reads_only_the_chats_organizations_collections(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    await db.create_collection(
        user_id, "Invoices", INVOICE_NO, organization_id=HARBOUR, writer=OWNER
    )
    await join_org(user_id, HARBOUR)
    await join_org(user_id, NORDKAI)
    monkeypatch.setattr(collections_tool, "is_feature_enabled", _enabled)

    async def describe_in(organization_id: str) -> str:
        session = await create_chat_session(
            user_id, dry_run=False, organization_id=organization_id
        )
        result = await collections_tool.CollectionTool().execute(
            user_id,
            session,
            f"c-{uuid.uuid4().hex[:6]}",
            action="describe",
            collection="Invoices",
        )
        return str(result.output)

    assert "No collection named 'Invoices'" in await describe_in(NORDKAI)
    assert "No collection named" not in await describe_in(HARBOUR)


@pytest.mark.parametrize("router", [collection_routes.router, page_routes.router])
def test_every_pages_and_collections_route_acts_in_the_requests_organization(
    router: fastapi.APIRouter,
):
    unscoped = [
        f"{sorted(route.methods)[0]} {route.path}"
        for route in router.routes
        if isinstance(route, fastapi.routing.APIRoute)
        and get_request_context not in _calls(route.dependant)
    ]

    assert unscoped == []


async def test_a_leavers_pages_and_collections_stay_with_the_organizations_owner(
    server: SpinTestServer,
):
    owner, leaver = await _user(), await _user()
    org = await _organization(owner, leaver)
    await db.create_collection(
        owner, "Invoices", INVOICE_NO, organization_id=org, writer=OWNER
    )
    theirs = await db.create_collection(
        leaver,
        "Invoices",
        INVOICE_NO,
        key_field="invoice_no",
        organization_id=org,
        writer=OWNER,
    )
    await db.write_rows(
        leaver, theirs.id, [{"invoice_no": "INV-1"}], writer=OWNER, organization_id=org
    )
    workflow = await _workflow(leaver, organization_id=org)
    await rule_store.set_rule(
        leaver,
        theirs.id,
        RuleSpec(name="Welcome", event="row_added", workflow=workflow.library_agent_id),
        workflow,
        organization_id=org,
    )
    page = await pages_db.create_page(
        leaver, "Board", _design("Board"), organization_id=org
    )
    await pages_db.set_page_pin(
        leaver, page.id, workflow.library_agent_id, organization_id=org
    )
    private = await db.create_collection(
        leaver, "Private", INVOICE_NO, organization_id=NORDKAI, writer=OWNER
    )

    await remove_org_member(org, leaver, requesting_user_id=owner)

    moved = await db.get_collection(owner, theirs.id, organization_id=org)
    row = await db.get_row(owner, theirs.id, key="INV-1", organization_id=org)
    rule = await CollectionRule.prisma().find_first(where={"collectionId": theirs.id})
    kept = await pages_db.get_page(owner, page.id, organization_id=org)
    assert moved is not None and moved.name == "Invoices (2)"
    assert row is not None
    assert rule is not None and (rule.userId, rule.pausedReason) == (owner, LEFT_RULE)
    assert kept is not None and kept.pinned_library_agent_id is None
    assert await db.get_collection(leaver, theirs.id, organization_id=org) is None
    assert await pages_db.get_page(leaver, page.id, organization_id=org) is None
    left = await db.get_collection(leaver, private.id, organization_id=NORDKAI)
    assert left is not None


async def _enabled(*_args: object, **_kwargs: object) -> bool:
    return True


def _calls(dependant: Dependant) -> set[object]:
    return {dependant.call} | {
        call for sub in dependant.dependencies for call in _calls(sub)
    }


def _design(title: str) -> dict:
    return {"title": title, "sections": [{"kind": "text", "body": "Notes"}]}


async def _organization(owner: str, member: str) -> str:
    org_id = f"org-{uuid.uuid4().hex[:12]}"
    await Organization.prisma().create(
        data={"id": org_id, "name": "Harbour Logistics", "slug": org_id}
    )
    await OrgMember.prisma().create(
        data={"orgId": org_id, "userId": owner, "isOwner": True, "isAdmin": True}
    )
    await OrgMember.prisma().create(data={"orgId": org_id, "userId": member})
    return org_id


async def _workflow(user_id: str, *, organization_id: str | None) -> RuleWorkflow:
    graph = await AgentGraph.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "version": 1,
            "userId": user_id,
            "name": "Invoice intake",
        }
    )
    agent = await LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "isCreatedByUser": True,
            **({"organizationId": organization_id} if organization_id else {}),
        }
    )
    return RuleWorkflow(
        library_agent_id=agent.id,
        name="Invoice intake",
        input_names=[],
        required_inputs=[],
    )


async def _user() -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"tenancy-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Priya",
        }
    )
    return user.id
