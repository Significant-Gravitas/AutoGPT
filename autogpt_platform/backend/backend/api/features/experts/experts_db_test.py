import asyncio
import functools
import itertools
import re
import uuid
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from test import load_store_agents as store_assets
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import httpx
import prisma.enums
import prisma.errors
import prisma.models
import pydantic
import pytest
import pytest_asyncio
from fastapi import HTTPException

import backend.api.features.store.model as store_model
from backend.api.features.experts import experts_db, raise_attachments
from backend.api.features.experts import reset as expert_reset
from backend.api.features.experts import routine_jobs, routines, scheduling, seed
from backend.api.features.experts import setup as expert_setup
from backend.api.features.experts import visibility
from backend.api.features.experts.models import (
    EXPERT_DAY_ONE_MAX_ITEMS,
    Expert,
    ExpertBundledSkill,
    ExpertDayOneItem,
    ExpertSoulFieldsPatch,
    ExpertSoulUpdate,
    HireResult,
    RaiseAttachment,
    VoiceSample,
    encode_voice_preferences,
)
from backend.api.features.experts.raise_profile import DraftedProfile
from backend.api.features.experts.roster import RosterError, load_roster
from backend.api.features.graph_executions.review.model import ReviewItem
from backend.api.features.graph_executions.review.service import process_reviews
from backend.api.features.library import db as library_db
from backend.api.features.library import model as library_model
from backend.api.features.orgs import db as orgs_db
from backend.api.features.store.categories import StoreCategory
from backend.api.features.store.skill_catalog_checkout import (
    catalog_checkout,
    catalog_overridden,
)
from backend.api.features.store.skill_catalog_release import CatalogError, load_catalog
from backend.api.model import CreateGraph
from backend.blocks.io import AgentInputBlock
from backend.copilot import db as copilot_db
from backend.copilot import model as copilot_model
from backend.copilot.credential_selection import CredentialPin
from backend.copilot.model import ChatSession, create_chat_session
from backend.copilot.tools.models import ErrorResponse
from backend.copilot.tools.routines import ScheduleRoutineTool
from backend.copilot.tools.skills import (
    _NAME_RE,
    list_user_skills,
    read_user_skill_with_body,
    store_user_skill,
)
from backend.copilot.tools.skills_test import _FakeWorkspaceManager, _patch_skills_path
from backend.data.checked_writes_test_support import row_held
from backend.data.db import prisma as db_client
from backend.data.expert_access import owned_rows_where
from backend.data.graph import Graph, GraphSettings, Node
from backend.data.human_review import get_pending_reviews_for_user
from backend.data.onboarding import get_user_onboarding
from backend.data.onboarding_steps import OnboardingStep
from backend.data.tenancy import tenancy_for_new_row
from backend.data.user import get_or_create_user
from backend.executor import utils as execution_utils
from backend.util.background import _background_tasks
from backend.util.clients import get_database_manager_async_client
from backend.util.exceptions import ConflictError, ExpertRunPausedError, NotFoundError
from backend.util.feature_flag import Flag
from backend.util.json import SafeJson
from backend.util.posthog_events import PostHogEvent
from backend.util.test import SpinTestServer, join_test_org

# Everything below that names a catalog expert or reads its content checks a
# rule the catalog must always meet, never the catalog's current copy: pinning
# exact titles, timings, roles or lists here would turn every catalog edit into
# an edit of this suite. The catalog's own check validates the content.
SKILLS_ONLY_ROSTER = ("Devon", "Riley", "Jordan")
OPERATIONS_EXPERTS = ("Harper", "Vera", "Ellis")
FINANCE_AND_ANALYTICS_EXPERTS = ("Mina", "Theo", "Quinn")

# A preload cadence fires unattended on every new hire, so it may only go on a
# workflow that acts on nothing outside the platform (PreloadSeed.cron), at a
# cadence we have reviewed: a typo such as "* * * * *" burns users' credits, and
# the catalog's own check only requires a string. Scheduling a new workflow, or
# a new cron on one listed here, is a deliberate edit to this map.
UNATTENDED_SAFE_PRELOADS: dict[str, set[str]] = {}
_WEEKDAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
# A day-one title or timing that reads as a recurring cadence or a time of
# day ("weekly", "every Monday", "twice a week", "9am", "at 09:00"): "day 1",
# "on request", "after CRM export", "once your numbers are connected" and
# "with every ad" pass.
_CLOCK_PERIODS = (
    "days?|weeks?|months?|quarters?|years?|hours?|mornings?|evenings?|nights?"
    rf"|weekdays?|business days?|{_WEEKDAYS}"
)
_CLOCK_COPY = re.compile(
    r"\b(?:daily|weekly|bi-?weekly|fortnightly|monthly|quarterly|nightly|hourly"
    r"|annually|yearly|weekdays|business days?"
    rf"|(?:every|each) (?:\w+ )?(?:{_CLOCK_PERIODS})"
    r"|(?:once|twice|\w+ times) (?:a|per) (?:day|week|month|quarter|year)"
    rf"|(?:{_WEEKDAYS})s)\b"
    r"|\b\d{1,2}(?::\d{2})?\s*[ap]\.?m\b"
    r"|\b(?:[01]?\d|2[0-3]):[0-5]\d\b",
    re.IGNORECASE,
)
EXPECTED_WAVE_THREE = (
    "Sasha",
    "Priya",
    "Marco",
    "Noor",
    "Casey",
    "Ines",
    "Omar",
    "Lena",
    "Kai",
)


@pytest.fixture(scope="session", autouse=True)
def mock_embedding_functions():
    """Mock embedding functions to avoid database/API dependencies
    (mirrors backend/data/graph_test.py)."""
    with patch(
        "backend.api.features.store.db.ensure_embedding",
        new_callable=AsyncMock,
        return_value=True,
    ):
        yield


_seeded_template_ids: list[str] = []
_seeded_user_ids: list[str] = []
_seeded_skill_listing_ids: list[str] = []
# Seed graphs a test moved to the official creator: no seed user's deletion
# takes them along any more, so they are deleted by id.
_transferred_graph_ids: list[str] = []

# The hire as production calls it: returns before its setup job has run.
_hire_without_waiting = experts_db.hire_expert


@pytest.fixture(autouse=True)
def hire_waits_for_setup(monkeypatch):
    """Most tests assert on what a hire installs, so let them read it back
    once the background setup has finished."""

    async def hire_and_finish_setup(user_id, template_id, name, surface=None, via=None):
        result = await _hire_without_waiting(user_id, template_id, name, surface, via)
        await _finish_hire_setup()
        row = await prisma.models.Expert.prisma().find_unique(
            where={"id": result.expert.id}, include=experts_db.WORKFLOW_INCLUDE
        )
        assert row is not None
        return HireResult(expert=experts_db.to_model(row))

    monkeypatch.setattr(experts_db, "hire_expert", hire_and_finish_setup)
    monkeypatch.setattr(experts_db, "_SETUP_RETRY_DELAY_SECONDS", 0)


async def _finish_hire_setup() -> None:
    from backend.util.background import _background_tasks

    await asyncio.gather(
        *(t for t in _background_tasks if t.get_name().startswith("hire-setup-"))
    )


@pytest.fixture(autouse=True)
async def delete_rows_this_test_seeded():
    """Delete the templates, hires and seed users the test created.

    Without it a run against the shared dev database leaves every template and
    hire behind; 4,689 stray templates had accumulated by 2026-09-11.
    """
    yield
    template_ids, user_ids = list(_seeded_template_ids), list(_seeded_user_ids)
    # Clear only once the deletion succeeded: a raise here keeps the ids so the
    # next teardown retries them, and re-deleting a gone row is a no-op.
    await _delete_seeded_rows(template_ids, user_ids)
    _seeded_template_ids.clear()
    _seeded_user_ids.clear()
    await _delete_transferred_graphs(list(_transferred_graph_ids))
    _transferred_graph_ids.clear()
    # Roster seeds need a Skills Hub listing for every bundled slug, so
    # _ensure_skill_listings creates the ones missing; skill_db_test.py's
    # fixture requires that table empty, so undo exactly those here.
    listing_ids = list(_seeded_skill_listing_ids)
    await prisma.models.SkillListingVersion.prisma().delete_many(
        where={"skillListingId": {"in": listing_ids}}
    )
    await prisma.models.SkillListing.prisma().delete_many(
        where={"id": {"in": listing_ids}}
    )
    _seeded_skill_listing_ids.clear()


async def _delete_seeded_rows(template_ids: list[str], user_ids: list[str]) -> None:
    if template_ids:
        # Hires outlive their template (sourceTemplateId is SET NULL), so they go first.
        await prisma.models.Expert.prisma().delete_many(
            where={"sourceTemplateId": {"in": template_ids}}
        )
        await prisma.models.Expert.prisma().delete_many(
            where={"id": {"in": template_ids}}
        )
    if not user_ids:
        return
    # Every FK to User that is not ON DELETE CASCADE has to be cleared by hand,
    # deepest first: a listing still pointing at a seed user's graph blocks the
    # cascade that would delete that graph.
    graphs = await prisma.models.AgentGraph.prisma().find_many(
        where={"userId": {"in": user_ids}}
    )
    graph_ids = [graph.id for graph in graphs]
    if graph_ids:
        await prisma.models.StoreListing.prisma().delete_many(
            where={"agentGraphId": {"in": graph_ids}}
        )
    await prisma.models.StoreListingReview.prisma().delete_many(
        where={"reviewByUserId": {"in": user_ids}}
    )
    await prisma.models.StoreListing.prisma().delete_many(
        where={"owningUserId": {"in": user_ids}}
    )
    await prisma.models.CreditTransaction.prisma().delete_many(
        where={"userId": {"in": user_ids}}
    )
    await prisma.models.AgentPreset.prisma().delete_many(
        where={"userId": {"in": user_ids}}
    )
    await prisma.models.LibraryAgent.prisma().delete_many(
        where={"userId": {"in": user_ids}}
    )
    await prisma.models.IntegrationWebhook.prisma().delete_many(
        where={"userId": {"in": user_ids}}
    )
    await prisma.models.User.prisma().delete_many(where={"id": {"in": user_ids}})


async def _delete_transferred_graphs(graph_ids: list[str]) -> None:
    """Delete the seed graphs a test moved to the official creator, after
    what still points at them: their listings, and the presets and library
    entries that would block the delete."""
    if not graph_ids:
        return
    of_the_graphs = {"agentGraphId": {"in": graph_ids}}
    await prisma.models.StoreListing.prisma().delete_many(where=of_the_graphs)
    presets = await prisma.models.AgentPreset.prisma().find_many(where=of_the_graphs)
    preset_ids = [preset.id for preset in presets]
    await prisma.models.AgentNodeExecutionInputOutput.prisma().delete_many(
        where={"agentPresetId": {"in": preset_ids}}
    )
    await prisma.models.AgentPreset.prisma().delete_many(
        where={"id": {"in": preset_ids}}
    )
    await prisma.models.LibraryAgent.prisma().delete_many(where=of_the_graphs)
    await prisma.models.AgentGraph.prisma().delete_many(where={"id": {"in": graph_ids}})


@pytest_asyncio.fixture(autouse=True)
async def absorb_a_stale_event_loop(server: SpinTestServer):
    """An earlier test can leave the shared Prisma client bound to a loop that
    has since closed; only the first query on the new loop fails, and the engine
    re-establishes itself. Spend that failure here rather than in a fixture."""
    try:
        await db_client.execute_raw("SELECT 1")
    except RuntimeError as error:
        if "Event loop is closed" not in str(error):
            raise


@functools.cache
def _load_catalog_roster() -> tuple[Path, tuple[seed.RosterEntry, ...]] | str:
    """The shipped roster from the skills catalog, loaded once.

    Returns the catalog root and its entries, or why it could not be read, so
    a run pointed at another catalog it cannot read skips the roster tests.
    The bundled catalog failing to load raises.
    """
    try:
        root = catalog_checkout().root
        return root, tuple(load_roster(root))
    except (RosterError, CatalogError, OSError, httpx.HTTPError) as exc:
        if not catalog_overridden():
            raise
        return f"skills catalog roster unavailable: {exc}"


@pytest.fixture(scope="session")
def real_roster() -> list[seed.RosterEntry]:
    """The roster the catalog ships (``experts/*.yml``). Read-only: tests
    that seed it go through ``fixture_roster``."""
    loaded = _load_catalog_roster()
    if isinstance(loaded, str):
        pytest.skip(loaded)
    return list(loaded[1])


@pytest.fixture(scope="session")
def catalog_root(real_roster: list[seed.RosterEntry]) -> Path:
    loaded = _load_catalog_roster()
    assert not isinstance(loaded, str)
    return loaded[0]


@pytest.fixture(scope="session")
def roster_by_name(real_roster: list[seed.RosterEntry]) -> dict[str, seed.RosterEntry]:
    return {entry["name"]: entry for entry in real_roster}


def _live_roster_keys_and_names() -> tuple[frozenset[str], frozenset[str]]:
    loaded = _load_catalog_roster()
    if isinstance(loaded, str):
        # Without the catalog no test can get at the shipped entries either.
        return frozenset(), frozenset()
    return (
        frozenset(entry["key"] for entry in loaded[1]),
        frozenset(entry["name"] for entry in loaded[1]),
    )


@pytest.fixture(autouse=True)
def refuse_to_seed_the_live_roster(monkeypatch):
    """Fail a test that writes a roster template under a shipped key or name.

    ``seed._find_template`` resolves a template by its catalog key, and falls
    back to the display name for an unkeyed row, so seeding a real key or name
    against a shared database adopts the live roster rows and rewrites them
    and every hire made from them — four sessions have done it by accident.
    Tests that need the seed take ``fixture_roster``.
    """
    upsert = seed._upsert_template

    async def guarded(
        entry: seed.RosterEntry, previous: prisma.models.Expert | None
    ) -> prisma.models.Expert:
        live_keys, live_names = _live_roster_keys_and_names()
        if entry["key"] in live_keys or entry["name"] in live_names:
            pytest.fail(
                f"seeding '{entry['key']}' ('{entry['name']}') would rewrite the "
                "live roster template and its hires; seed through the "
                "fixture_roster fixture"
            )
        return await upsert(entry, previous)

    monkeypatch.setattr(seed, "_upsert_template", guarded)


async def _make_listing(slug: str) -> prisma.models.SkillListing:
    """A Skills Hub listing with an approved, available active version."""
    listing = await prisma.models.SkillListing.prisma().create(
        data={"slug": slug, "hasApprovedVersion": True}
    )
    version = await prisma.models.SkillListingVersion.prisma().create(
        data={
            "skillListingId": listing.id,
            "name": slug.replace("-", " ").title(),
            "description": f"{slug} description",
            "body": "# body\n",
            "triggers": ["t1"],
            "categories": ["content"],
            "requiredProviders": ["google"],
            "isAvailable": True,
            "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
        }
    )
    updated = await prisma.models.SkillListing.prisma().update(
        where={"id": listing.id},
        data={"activeVersionId": version.id},
        include={"ActiveVersion": True},
    )
    assert updated is not None
    return updated


async def _ensure_skill_listings(slugs: set[str]) -> None:
    """Give every slug a Skills Hub listing, as publishing the catalog would
    before it seeds the roster. Only the listings created here are deleted at
    teardown."""
    existing = await prisma.models.SkillListing.prisma().find_many(
        where={"slug": {"in": sorted(slugs)}}
    )
    have = {listing.slug for listing in existing}
    for slug in sorted(slugs - have):
        _seeded_skill_listing_ids.append((await _make_listing(slug)).id)


def _roster_entry(**overrides: object) -> seed.RosterEntry:
    """A complete roster entry under a unique key and name, so seeding it can
    never adopt a live template."""
    suffix = uuid.uuid4().hex[:8]
    entry: seed.RosterEntry = {
        "key": f"test-{suffix}",
        "name": f"Maria {suffix}",
        "role": "Marketing",
        "job_title": "Marketing Generalist",
        "tagline": "Does all of marketing.",
        "avatar_url": "/experts/maria.svg",
        "bio": "Maria is a generalist marketer.",
        "bundled_skills": [],
        "categories": ["marketing"],
        "identity": "You are Maria, a generalist.",
        "voice_preferences": "Clear and confident.",
        "voice_samples": [],
        "boundaries": "Never invent customer evidence.",
        "day_one": [],
        "preloads": [],
        "routines": [],
    }
    return cast(seed.RosterEntry, {**entry, **overrides})


async def _templates_by_key(keys: list[str]) -> dict[str, prisma.models.Expert]:
    rows = await prisma.models.Expert.prisma().find_many(
        where={"isTemplate": True, "templateKey": {"in": keys}}
    )
    return {row.templateKey: row for row in rows if row.templateKey is not None}


async def _seeded_template_ids_of(roster: dict[str, seed.RosterEntry]) -> list[str]:
    """The template ids ``seed_roster`` wrote for *roster*, in roster order."""
    keys = [entry["key"] for entry in roster.values()]
    templates = await _templates_by_key(keys)
    return [templates[key].id for key in keys if key in templates]


@pytest.fixture
async def fixture_roster(server: SpinTestServer, real_roster):
    """The shipped roster under non-colliding keys and names, with a Skills
    Hub listing for every skill it bundles.

    Only ``key`` and ``name`` differ from the catalog's files, so a test still
    checks the personas, preloads and copy we ship. Pass the values to
    ``seed.seed_roster``. Returns shipped name -> its entry.
    """
    suffix = uuid.uuid4().hex[:8]

    def rename(entry: seed.RosterEntry) -> seed.RosterEntry:
        return {
            **entry,
            "key": f"{entry['key']}-{suffix}",
            "name": f"{entry['name']} {suffix}",
        }

    roster = {entry["name"]: rename(entry) for entry in real_roster}
    await _ensure_skill_listings(
        {slug for entry in roster.values() for slug in entry["bundled_skills"]}
    )
    yield roster
    seeded = await _templates_by_key([entry["key"] for entry in roster.values()])
    _seeded_template_ids.extend(template.id for template in seeded.values())


@pytest.fixture
async def test_user():
    return await _create_seed_user()


@pytest.fixture
async def other_user():
    return await _create_seed_user()


def _marketplace_workflow(listing_id: str) -> list[RaiseAttachment]:
    return [RaiseAttachment(kind="workflow", source="marketplace", id=listing_id)]


def _library_workflow(library_agent_id: str) -> list[RaiseAttachment]:
    return [RaiseAttachment(kind="workflow", source="library", id=library_agent_id)]


def _library_skill(slug: str) -> list[RaiseAttachment]:
    return [RaiseAttachment(kind="skill", source="library", id=slug)]


def _marketplace_skill(slug: str) -> list[RaiseAttachment]:
    return [RaiseAttachment(kind="skill", source="marketplace", id=slug)]


async def _create_seed_user():
    suffix = uuid.uuid4().hex[:8]
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"expert-seed-{suffix}@example.com",
            "name": "Seed Owner",
        }
    )
    _seeded_user_ids.append(user.id)
    return user


async def _seed_store_listing(
    server: SpinTestServer,
    approved: bool = True,
    extra_block_ids: list[str] | None = None,
    input_value: str | None = "seeded",
) -> str:
    """Create a graph plus a store listing on top of it.

    Returns the StoreListingVersion ID, ready for
    ``add_store_agent_to_library``. With ``approved=False`` the version is
    left in its submitted PENDING state. Pass ``extra_block_ids`` to put more
    blocks in the graph — a credentialed one gives the listing an integration
    to summarise. Mirrors the seeding pattern from
    ``backend/data/graph_test.py::test_access_store_listing_graph``.

    ``input_value=None`` leaves the graph's one input without a default,
    which is what makes it a required user-supplied field.
    """
    owner = await _create_seed_user()
    admin = await _create_seed_user()

    graph = Graph(
        name=f"Expert seed graph {uuid.uuid4().hex[:8]}",
        description="Seed graph for expert workflow installs",
        nodes=[
            Node(
                block_id=AgentInputBlock().id,
                input_default={"name": "input_1"}
                | ({} if input_value is None else {"value": input_value}),
            ),
            *(Node(block_id=block_id) for block_id in extra_block_ids or []),
        ],
        links=[],
    )
    created_graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=graph), owner.id
    )

    # A Profile is required for store submissions; get_or_create_user
    # already ensures one for every user.
    listing = await server.agent_server.test_create_store_listing(
        store_model.StoreSubmissionRequest(
            graph_id=created_graph.id,
            graph_version=created_graph.version,
            slug=created_graph.id,
            name=f"Seed listing {uuid.uuid4().hex[:8]}",
            sub_heading="Seed sub heading",
            video_url=None,
            image_urls=[],
            description="Seed description",
            categories=["operations"],
        ),
        owner.id,
    )
    slv_id = listing.listing_version_id
    assert slv_id is not None, "Failed to create store listing"

    if approved:
        await server.agent_server.test_review_store_listing(
            store_model.ReviewSubmissionRequest(
                store_listing_version_id=slv_id,
                is_approved=True,
                comments="seed",
            ),
            user_id=admin.id,
        )
    return slv_id


async def _seed_own_library_agent(
    server: SpinTestServer, user_id: str
) -> tuple[str, str]:
    """Create an unpublished graph owned by *user_id*, returning its
    LibraryAgent id and name — the private case that has no store listing."""
    name = f"Private graph {uuid.uuid4().hex[:8]}"
    graph = Graph(
        name=name,
        description="Never published to the marketplace",
        nodes=[Node(block_id=AgentInputBlock().id, input_default={"name": "input_1"})],
        links=[],
    )
    created_graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=graph), user_id
    )
    library_agent = await prisma.models.LibraryAgent.prisma().find_first(
        where={"userId": user_id, "agentGraphId": created_graph.id}
    )
    assert library_agent is not None, "Graph creation did not make a LibraryAgent"
    return library_agent.id, name


async def _load_roster_store_assets() -> dict[str, str]:
    """Load the checked-in production store assets (StoreAgent_rows.csv plus
    the matching graph JSONs) for every roster preload slug into the test DB,
    published under the official creator — the exact data ``load-store-agents``
    deploys. Idempotent: the loaders skip rows that already exist.

    The bundled skills are not loaded here: ``fixture_roster`` gives each one
    a Skills Hub listing, because ``_resolve_roster_skills`` fails the whole
    seed when a bundled slug has none — the ordering a deploy follows too.

    Returns slug -> the CSV's StoreListingVersion id, the version a hire is
    expected to install. A roster slug with no checked-in asset fails here
    instead of being silently substituted by a synthetic listing.
    """
    await store_assets.create_user_and_profile(db_client)
    organization_id, team_id = await tenancy_for_new_row(
        store_assets.AUTOGPT_USER_ID, None
    )
    metadata = await store_assets.load_csv_metadata()
    by_slug = {m["slug"]: m for m in metadata.values() if m["is_available"]}
    expected: dict[str, str] = {}
    for slug in sorted(_store_asset_slugs()):
        assert slug in by_slug, f"Expected roster slug '{slug}' has no store asset"
        meta = by_slug[slug]
        version_id = meta["store_listing_version_id"]
        agent_json = await store_assets.load_agent_json(
            store_assets.AGENTS_DIR / f"agent_{version_id}.json"
        )
        graph_id, graph_version = await store_assets.create_agent_graph(
            db_client, agent_json, set(), organization_id, team_id
        )
        await store_assets.create_store_listing(
            db_client, graph_id, graph_version, meta, organization_id
        )
        expected[slug] = version_id
    return expected


def _roster_preload_slugs(roster: Iterable[seed.RosterEntry]) -> set[str]:
    return {preload["slug"] for entry in roster for preload in entry["preloads"]}


def _store_asset_slugs() -> set[str]:
    """The store assets the roster tests load: every preload the shipped roster
    names, plus the listings the cadence-migration tests seed hires with."""
    loaded = _load_catalog_roster()
    roster = () if isinstance(loaded, str) else loaded[1]
    removed = {slug for slug, _ in seed.REMOVED_TEMPLATE_CADENCES}
    return _roster_preload_slugs(roster) | removed


async def _hire_roster_and_assert_preloads(
    roster: dict[str, seed.RosterEntry],
    templates: dict[str, prisma.models.Expert],
    expected: dict[str, str],
) -> dict[str, HireResult]:
    scheduler = AsyncMock()
    scheduler.add_execution_schedule = AsyncMock(
        return_value=SimpleNamespace(id="sched-1")
    )
    results: dict[str, HireResult] = {}
    hire_user = await _create_seed_user()
    with patch.object(scheduling, "get_scheduler_client", return_value=scheduler):
        for index, (persona, entry) in enumerate(roster.items()):
            if index and index % experts_db.ACTIVE_EXPERT_LIMIT == 0:
                hire_user = await _create_seed_user()
            result = await experts_db.hire_expert(
                hire_user.id, templates[entry["name"]].id, None
            )
            assert result.expert.setup_status == "ready"
            assert {w.store_listing_version_id for w in result.expert.workflows} == {
                expected[p["slug"]] for p in entry["preloads"]
            }
            results[persona] = result
    return results


async def _transfer_listing_to_official_creator(slv_id: str) -> None:
    """Re-own an ad-hoc test listing to the official creator so seed slug
    resolution (creator-scoped) can see it."""
    await store_assets.create_user_and_profile(db_client)
    listing = await prisma.models.StoreListing.prisma().find_first(
        where={"activeVersionId": slv_id}
    )
    assert listing is not None
    _transferred_graph_ids.append(listing.agentGraphId)
    organization_id, _ = await orgs_db.get_user_default_team(
        store_assets.AUTOGPT_USER_ID
    )
    assert organization_id is not None
    async with db_client.tx() as tx:
        await prisma.models.AgentGraph.prisma(tx).update_many(
            where={"id": listing.agentGraphId},
            data={
                "userId": store_assets.AUTOGPT_USER_ID,
                "organizationId": organization_id,
                "teamId": None,
            },
        )
        await prisma.models.StoreListing.prisma(tx).update(
            where={"id": listing.id},
            data={
                "owningUserId": store_assets.AUTOGPT_USER_ID,
                "owningOrgId": organization_id,
            },
        )
        await prisma.models.StoreListingVersion.prisma(tx).update_many(
            where={"storeListingId": listing.id},
            data={"organizationId": organization_id, "teamId": None},
        )


async def _seed_template(
    name: str,
    preload_listings: list[str],
    preload_crons: dict[str, str] | None = None,
    bundled: list[str] | None = None,
) -> prisma.models.Expert:
    """Create an Expert roster template plus its preload and bundled-skill rows.

    The stored name gets a unique suffix so ad-hoc test templates never
    collide with the catalog roster's real names — seed._find_template falls
    back to the name for an unkeyed template, and a bare "Maria" here would be
    silently adopted and overwritten by a seed of the real roster.
    """
    template = await prisma.models.Expert.prisma().create(
        data={
            "name": f"{name} {uuid.uuid4().hex[:8]}",
            "role": f"{name}'s role",
            "identity": f"You are {name}, an expert.",
            "isTemplate": True,
        }
    )
    _seeded_template_ids.append(template.id)
    for slv_id in preload_listings:
        await prisma.models.ExpertWorkflow.prisma().create(
            data={
                "expertId": template.id,
                "storeListingVersionId": slv_id,
                "scheduleCron": (preload_crons or {}).get(slv_id),
            }
        )
    for position, listing_id in enumerate(bundled or []):
        await prisma.models.ExpertSkillListing.prisma().create(
            data={
                "expertId": template.id,
                "skillListingId": listing_id,
                "position": position,
            }
        )
    return template


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_expert_is_idempotent(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    await prisma.models.Expert.prisma().update(
        where={"id": template.id}, data={"jobTitle": "Marketing Manager"}
    )
    first = await experts_db.hire_expert(test_user.id, template.id, None)
    second = await experts_db.hire_expert(test_user.id, template.id, None)
    assert first.expert.id == second.expert.id
    assert not first.expert.is_template
    assert first.expert.source_template_id == template.id
    assert first.expert.job_title == "Marketing Manager"


@pytest.fixture
async def make_hub_listing(server: SpinTestServer):
    made: list[prisma.models.SkillListing] = []

    async def make() -> prisma.models.SkillListing:
        made.append(await _make_listing(f"bundled-{uuid.uuid4().hex[:8]}"))
        return made[-1]

    yield make
    for listing in made:
        await prisma.models.SkillListingVersion.prisma().delete_many(
            where={"skillListingId": listing.id}
        )
        await prisma.models.SkillListing.prisma().delete(where={"id": listing.id})


@pytest.fixture
async def hub_listing(make_hub_listing):
    return await make_hub_listing()


@pytest.mark.asyncio(loop_scope="session")
async def test_templates_resolve_bundled_skills_by_listing_id_in_roster_order(
    server: SpinTestServer, hub_listing, make_hub_listing
):
    first = await make_hub_listing()
    bundling = await _seed_template(
        name="Maria", preload_listings=[], bundled=[first.id, hub_listing.id]
    )
    # A slug on the row is not a relation: only a listing id links a skill.
    naming = await _seed_template(name="Max", preload_listings=[])
    await prisma.models.Expert.prisma().update(
        where={"id": naming.id}, data={"skills": [hub_listing.slug]}
    )

    linked, unlinked = await experts_db.with_bundled_skills(
        [experts_db.to_model(bundling), experts_db.to_model(naming)], None
    )

    assert [skill.id for skill in linked.bundled_skills] == [first.id, hub_listing.id]
    # The title is the body's heading — `_make_listing` writes "# body" — and
    # never the version's `name`, which is a slug.
    assert linked.bundled_skills[1] == ExpertBundledSkill(
        id=hub_listing.id,
        slug=hub_listing.slug,
        title="body",
        description=f"{hub_listing.slug} description",
    )
    assert unlinked.bundled_skills == []


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_installs_the_hub_skills_the_template_bundles(
    server: SpinTestServer, test_user, hub_listing
):
    template = await _seed_template(
        name="Maria", preload_listings=[], bundled=[hub_listing.id]
    )

    with _patch_skills_path(_FakeWorkspaceManager()):
        hired = await experts_db.hire_expert(test_user.id, template.id, None)
        installed = await read_user_skill_with_body(
            test_user.id, hub_listing.slug, expert_id=hired.expert.id
        )

    assert installed is not None
    assert installed.description == f"{hub_listing.slug} description"
    assert hired.expert.skills == [hub_listing.slug]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_failed_bundled_skill_install_does_not_fail_the_hire(
    server: SpinTestServer, test_user, hub_listing, monkeypatch
):
    install = AsyncMock(side_effect=RuntimeError("storage down"))
    _patch_install(monkeypatch, install)
    template = await _seed_template(
        name="Maria", preload_listings=[], bundled=[hub_listing.id]
    )

    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    assert install.await_count == experts_db._SETUP_ATTEMPTS
    assert hired.expert.skills == []
    assert hired.expert.setup_status == "failed"
    assert len(hired.expert.setup_failures) == 1


def _patch_install(monkeypatch, install: AsyncMock) -> None:
    """Serve the hire's batch install from a per-slug *install* double."""

    async def batch(user_id, slugs, *, expert_id):
        outcomes = []
        for slug in slugs:
            try:
                outcomes.append(await install(user_id, slug, expert_id=expert_id))
            except Exception as e:
                outcomes.append(e)
        return outcomes

    monkeypatch.setattr(experts_db.skill_db, "install_marketplace_skills", batch)


def _recording_install(**kwargs):
    """A skill install that records the name the way the real one does."""

    async def install(user_id, slug, *, expert_id):
        await experts_db.add_expert_skill_name(user_id, expert_id, slug)

    return AsyncMock(side_effect=install, **kwargs)


async def _template_with_setup(server, hub_listing) -> prisma.models.Expert:
    """A template that ships a preload, a bundled skill and a routine."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(
        name="Maria", preload_listings=[slv_id], bundled=[hub_listing.id]
    )
    await prisma.models.ExpertRoutine.prisma().create(
        data={
            "expertId": template.id,
            "key": "queue-sweep",
            "title": "Sweep the queue",
            "prompt": "Read the queue.",
            "crons": ["H 9 * * 1-5"],
        }
    )
    return template


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_returns_before_any_skill_is_installed(
    server: SpinTestServer, test_user, hub_listing, monkeypatch
):
    release = asyncio.Event()
    record = _recording_install()

    async def slow_install(user_id, slug, *, expert_id):
        await release.wait()
        await record(user_id, slug, expert_id=expert_id)

    _patch_install(monkeypatch, AsyncMock(side_effect=slow_install))
    template = await _seed_template(
        name="Maria", preload_listings=[], bundled=[hub_listing.id]
    )

    # Kills: awaiting the setup inside the request (the hire never returns).
    hired = await asyncio.wait_for(
        _hire_without_waiting(test_user.id, template.id, None), timeout=10
    )
    assert hired.expert.setup_status == "installing"
    assert hired.expert.skills == []
    assert (
        await experts_db.expert_setup_status(test_user.id, hired.expert.id)
        == "installing"
    )

    release.set()
    await _finish_hire_setup()
    done = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert done is not None
    assert done.setup_status == "ready"
    assert done.skills == [hub_listing.slug]


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_setup_installs_everything_once_and_reruns_as_a_no_op(
    server: SpinTestServer, test_user, hub_listing, monkeypatch
):
    install = _recording_install()
    _patch_install(monkeypatch, install)
    template = await _template_with_setup(server, hub_listing)
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    assert hired.expert.setup_status == "ready"
    assert hired.expert.skills == [hub_listing.slug]
    assert len(hired.expert.workflows) == 1
    install.reset_mock()

    # Kills: dropping any of the three "already installed" filters.
    with patch.object(
        experts_db.library_db, "add_store_agent_to_library", new_callable=AsyncMock
    ) as add_agent:
        await experts_db._run_hire_setup(test_user.id, hired.expert.id, template.id)
    install.assert_not_awaited()
    add_agent.assert_not_awaited()
    routines = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": hired.expert.id}
    )
    assert [r.key for r in routines] == ["queue-sweep"]
    assert (
        await experts_db.expert_setup_status(test_user.id, hired.expert.id) == "ready"
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_rehire_retries_a_failed_setup(
    server: SpinTestServer, test_user, hub_listing, monkeypatch
):
    _patch_install(monkeypatch, AsyncMock(side_effect=RuntimeError("storage down")))
    template = await _seed_template(
        name="Maria", preload_listings=[], bundled=[hub_listing.id]
    )
    failed = await experts_db.hire_expert(test_user.id, template.id, None)
    assert failed.expert.setup_status == "failed"

    _patch_install(monkeypatch, _recording_install())
    # Kills: an "existing" re-hire that does not re-claim the setup.
    with patch.object(experts_db, "emit_funnel_event") as emit:
        retried = await experts_db.hire_expert(test_user.id, template.id, None)
    emit.assert_not_called()
    assert retried.expert.id == failed.expert.id
    assert retried.expert.setup_status == "ready"
    assert retried.expert.setup_failures == []
    assert retried.expert.skills == [hub_listing.slug]


@pytest.mark.asyncio(loop_scope="session")
async def test_concurrent_rehires_start_one_setup(
    server: SpinTestServer, test_user, monkeypatch
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await prisma.models.Expert.prisma().update(
        where={"id": hired.expert.id},
        data={"setupStatus": prisma.enums.ExpertSetupStatus.FAILED},
    )
    spawn = MagicMock(side_effect=lambda coro, name: coro.close())
    monkeypatch.setattr(experts_db, "spawn_background_task", spawn)

    # Kills: a claim that is not one conditional update.
    await asyncio.gather(
        _hire_without_waiting(test_user.id, template.id, None),
        _hire_without_waiting(test_user.id, template.id, None),
    )
    assert spawn.call_count == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_a_setup_whose_lease_ran_out_reads_failed_and_can_be_reclaimed(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    fresh = datetime.now(timezone.utc)
    await prisma.models.Expert.prisma().update(
        where={"id": hired.expert.id},
        data={
            "setupStatus": prisma.enums.ExpertSetupStatus.INSTALLING,
            "setupStartedAt": fresh,
        },
    )
    assert not await experts_db.claim_setup(hired.expert.id)

    await prisma.models.Expert.prisma().update(
        where={"id": hired.expert.id},
        data={"setupStartedAt": fresh - experts_db.SETUP_LEASE - timedelta(seconds=1)},
    )
    # Kills: trusting INSTALLING forever after the job's process died.
    assert (
        await experts_db.expert_setup_status(test_user.id, hired.expert.id) == "failed"
    )
    assert await experts_db.claim_setup(hired.expert.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_expert_is_idempotent_at_active_cap(server: SpinTestServer):
    owner = await _create_seed_user()
    template = await _seed_template(name="Maria", preload_listings=[])
    first = await experts_db.hire_expert(owner.id, template.id, None)
    await prisma.models.Expert.prisma().create_many(
        data=[
            {
                "ownerUserId": owner.id,
                "name": f"Filler {i}",
                "role": "",
                "identity": f"I'm Filler {i}.",
            }
            for i in range(experts_db.ACTIVE_EXPERT_LIMIT - 1)
        ]
    )

    second = await experts_db.hire_expert(owner.id, template.id, None)

    assert second.expert.id == first.expert.id


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_expert_enforces_active_expert_cap(server: SpinTestServer):
    owner = await _create_seed_user()
    template = await _seed_template(name="Maria", preload_listings=[])
    await prisma.models.Expert.prisma().create_many(
        data=[
            {
                "ownerUserId": owner.id,
                "name": f"Filler {i}",
                "role": "",
                "identity": f"I'm Filler {i}.",
            }
            for i in range(experts_db.ACTIVE_EXPERT_LIMIT)
        ]
    )

    with pytest.raises(experts_db.ExpertLimitExceededError):
        await experts_db.hire_expert(owner.id, template.id, None)

    assert (
        await prisma.models.Expert.prisma().count(
            where={"ownerUserId": owner.id, "sourceTemplateId": template.id}
        )
        == 0
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_and_raise_share_active_expert_cap(server: SpinTestServer):
    owner = await _create_seed_user()
    template = await _seed_template(name="Maria", preload_listings=[])
    await prisma.models.Expert.prisma().create_many(
        data=[
            {
                "ownerUserId": owner.id,
                "name": f"Filler {i}",
                "role": "",
                "identity": f"I'm Filler {i}.",
            }
            for i in range(experts_db.ACTIVE_EXPERT_LIMIT - 1)
        ]
    )

    results = await asyncio.gather(
        experts_db.hire_expert(owner.id, template.id, None),
        experts_db.create_raised_expert(owner.id, "Nova", None, None),
        return_exceptions=True,
    )

    assert sum(not isinstance(result, BaseException) for result in results) == 1
    assert (
        sum(
            isinstance(result, experts_db.ExpertLimitExceededError)
            for result in results
        )
        == 1
    )
    assert (
        await prisma.models.Expert.prisma().count(
            where={
                "ownerUserId": owner.id,
                "isTemplate": False,
                "isArchived": False,
            }
        )
        == experts_db.ACTIVE_EXPERT_LIMIT
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_creates_blank_owned_expert(server: SpinTestServer):
    owner = await _create_seed_user()
    raised = await experts_db.create_raised_expert(
        owner.id,
        name="Otto",
        role=None,
        voice_preferences=None,
    )
    assert not raised.expert.is_template
    assert raised.expert.source_template_id is None
    assert raised.expert.name == "Otto"
    assert "Otto" in raised.expert.identity
    assert raised.expert.workflows == []
    assert raised.failed_attachments == []
    assert raised.expert.id in {e.id for e in await experts_db.list_experts(owner.id)}


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_persists_avatar_and_color(server: SpinTestServer):
    owner = await _create_seed_user()
    raised = await experts_db.create_raised_expert(
        owner.id,
        name="Nova",
        role=None,
        voice_preferences=None,
        avatar_url="https://storage.googleapis.com/bucket/nova.png",
        color="sky-300",
        tagline="Finds your leads and their decision-makers.",
        job_title="Sales Development Rep",
    )
    assert raised.expert.avatar_url == "https://storage.googleapis.com/bucket/nova.png"
    assert raised.expert.color == "sky-300"
    assert raised.expert.job_title == "Sales Development Rep"
    assert raised.expert.tagline == "Finds your leads and their decision-makers."

    reloaded = await experts_db.get_expert(owner.id, raised.expert.id)
    assert reloaded is not None
    assert reloaded.avatar_url == "https://storage.googleapis.com/bucket/nova.png"
    assert reloaded.color == "sky-300"
    assert reloaded.tagline == "Finds your leads and their decision-makers."
    assert reloaded.job_title == "Sales Development Rep"


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_stores_about_as_identity(server: SpinTestServer):
    owner = await _create_seed_user()
    raised = await experts_db.create_raised_expert(
        owner.id,
        name="Nova",
        role=None,
        voice_preferences=None,
        about="Keeps replies short and always cites a source.",
    )
    assert raised.expert.identity == "Keeps replies short and always cites a source."

    reloaded = await experts_db.get_expert(owner.id, raised.expert.id)
    assert reloaded is not None
    assert reloaded.identity == "Keeps replies short and always cites a source."


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_falls_back_to_default_identity_without_about(
    server: SpinTestServer,
):
    owner = await _create_seed_user()
    raised = await experts_db.create_raised_expert(
        owner.id,
        name="Otto",
        role=None,
        voice_preferences=None,
    )
    assert raised.expert.identity == experts_db.raised_identity("Otto")


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_defaults_avatar_and_color_when_omitted(
    server: SpinTestServer,
):
    owner = await _create_seed_user()
    raised = await experts_db.create_raised_expert(
        owner.id,
        name="Otto",
        role=None,
        voice_preferences=None,
    )
    assert raised.expert.avatar_url is None
    assert raised.expert.color == ""


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_allows_multiple_per_owner(server: SpinTestServer):
    owner = await _create_seed_user()
    first = await experts_db.create_raised_expert(owner.id, "Otto", None, None)
    second = await experts_db.create_raised_expert(owner.id, "Nova", None, None)
    assert first.expert.id != second.expert.id
    owned = {e.id for e in await experts_db.list_experts(owner.id)}
    assert {first.expert.id, second.expert.id} <= owned


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_is_scoped_to_owner(server: SpinTestServer, other_user):
    owner = await _create_seed_user()
    raised = await experts_db.create_raised_expert(owner.id, "Otto", None, None)
    assert await experts_db.get_expert(other_user.id, raised.expert.id) is None
    assert await experts_db.get_expert(owner.id, raised.expert.id) is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_installs_marketplace_workflow(server: SpinTestServer):
    owner = await _create_seed_user()
    slv_id = await _seed_store_listing(server)
    raised = await experts_db.create_raised_expert(
        owner.id,
        name="Nova",
        role="Research Assistant",
        voice_preferences="Warm and detailed.",
        attachments=_marketplace_workflow(slv_id),
    )
    assert raised.expert.role == "Research Assistant"
    assert raised.expert.voice_preferences == "Warm and detailed."
    assert raised.failed_attachments == []
    assert len(raised.expert.workflows) == 1
    assert raised.expert.workflows[0].store_listing_version_id == slv_id


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_restores_existing_first_job_library_agent(
    server: SpinTestServer,
):
    owner = await _create_seed_user()
    slv_id = await _seed_store_listing(server)
    existing = await library_db.add_store_agent_to_library(slv_id, owner.id)
    existing_row = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": existing.id}
    )
    assert existing_row is not None
    original_tenancy = (existing_row.organizationId, existing_row.teamId)
    await prisma.models.LibraryAgent.prisma().update(
        where={"id": existing.id},
        data={"isDeleted": True, "isArchived": True},
    )

    raised = await experts_db.create_raised_expert(
        owner.id, "Nova", None, None, attachments=_marketplace_workflow(slv_id)
    )

    restored = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": existing.id}
    )
    assert restored is not None
    assert restored.isDeleted is False
    assert restored.isArchived is False
    assert (restored.organizationId, restored.teamId) == original_tenancy
    assert raised.expert.workflows[0].library_agent_id == existing.id


@pytest.mark.asyncio(loop_scope="session")
async def test_first_job_install_rolls_back_library_agent_on_link_race(
    server: SpinTestServer,
):
    """A concurrent raise already attached this listing, so the link insert
    loses the unique constraint: the transaction — including the library agent
    it created — rolls back, and the caller still sees success because the
    workflow is attached."""
    owner = await _create_seed_user()
    slv_id = await _seed_store_listing(server)
    # Raised in its owner's personal workspace, where its workflows install.
    organization_id, team_id = await orgs_db.get_user_default_team(owner.id)
    expert = await prisma.models.Expert.prisma().create(
        data={
            "ownerUserId": owner.id,
            "name": "Nova",
            "role": "",
            "identity": experts_db.raised_identity("Nova"),
            "organizationId": organization_id,
            "teamId": team_id,
        }
    )
    await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": expert.id,
            "storeListingVersionId": slv_id,
        }
    )

    await experts_db._install_first_job(owner.id, expert.id, slv_id)

    listing = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": slv_id}, include={"AgentGraph": True}
    )
    assert listing is not None
    assert listing.AgentGraph is not None
    assert (
        await prisma.models.LibraryAgent.prisma().count(
            where={
                "userId": owner.id,
                "agentGraphId": listing.AgentGraph.id,
                "agentGraphVersion": listing.AgentGraph.version,
            }
        )
        == 0
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_reports_failed_first_job(server: SpinTestServer):
    owner = await _create_seed_user()
    slv_id = await _seed_store_listing(server)
    with patch.object(
        experts_db.library_db,
        "add_store_agent_to_library_in_transaction",
        new_callable=AsyncMock,
        side_effect=RuntimeError("install exploded"),
    ):
        raised = await experts_db.create_raised_expert(
            owner.id, "Otto", None, None, attachments=_marketplace_workflow(slv_id)
        )
    assert not raised.expert.is_template
    assert raised.expert.workflows == []
    assert len(raised.failed_attachments) == 1
    assert raised.failed_attachments[0].reason == "installation_failed"


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_reports_vanished_graph_as_unavailable(
    server: SpinTestServer,
):
    """A graph that disappears during install is 'unavailable', not a failure."""
    owner = await _create_seed_user()
    slv_id = await _seed_store_listing(server)
    with patch.object(
        experts_db.library_db,
        "add_store_agent_to_library_in_transaction",
        new_callable=AsyncMock,
        side_effect=NotFoundError("Graph #x v1 not found or accessible"),
    ):
        raised = await experts_db.create_raised_expert(
            owner.id, "Otto", None, None, attachments=_marketplace_workflow(slv_id)
        )
    assert raised.expert.workflows == []
    assert len(raised.failed_attachments) == 1
    assert raised.failed_attachments[0].reason == "unavailable"


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_handles_braces_in_name(server: SpinTestServer):
    owner = await _create_seed_user()
    raised = await experts_db.create_raised_expert(owner.id, "a{b", None, None)
    assert raised.expert.name == "a{b"
    assert "a{b" in raised.expert.identity


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_degrades_when_first_job_vanishes_mid_flight(
    server: SpinTestServer,
):
    """A real withdrawal between precheck and locked install is rejected."""
    owner = await _create_seed_user()
    slv_id = await _seed_store_listing(server)
    create_row = experts_db._create_raised_expert_row

    async def create_then_withdraw(
        user_id: str,
        name: str,
        role: str | None,
        voice_preferences: str | None,
        **kwargs,
    ) -> prisma.models.Expert:
        expert = await create_row(user_id, name, role, voice_preferences, **kwargs)
        await prisma.models.StoreListingVersion.prisma().update(
            where={"id": slv_id}, data={"isAvailable": False}
        )
        return expert

    with patch.object(
        experts_db,
        "_create_raised_expert_row",
        new=create_then_withdraw,
    ):
        raised = await experts_db.create_raised_expert(
            owner.id, "Otto", None, None, attachments=_marketplace_workflow(slv_id)
        )
    assert raised.expert.workflows == []
    assert len(raised.failed_attachments) == 1
    assert raised.failed_attachments[0].reason == "unavailable"
    assert (
        await prisma.models.ExpertWorkflow.prisma().count(
            where={"expertId": raised.expert.id}
        )
        == 0
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_rejects_unapproved_first_job(server: SpinTestServer):
    owner = await _create_seed_user()
    pending_slv_id = await _seed_store_listing(server, approved=False)

    with pytest.raises(experts_db.FirstJobUnavailableError):
        await experts_db.create_raised_expert(
            owner.id,
            "Otto",
            None,
            None,
            attachments=_marketplace_workflow(pending_slv_id),
        )

    assert await experts_db.list_experts(owner.id) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_rejects_withdrawn_first_job(server: SpinTestServer):
    owner = await _create_seed_user()
    withdrawn_slv_id = await _seed_store_listing(server)
    await prisma.models.StoreListingVersion.prisma().update(
        where={"id": withdrawn_slv_id}, data={"isAvailable": False}
    )

    with pytest.raises(experts_db.FirstJobUnavailableError):
        await experts_db.create_raised_expert(
            owner.id,
            "Otto",
            None,
            None,
            attachments=_marketplace_workflow(withdrawn_slv_id),
        )

    assert await experts_db.list_experts(owner.id) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_rejects_pending_version_of_approved_graph(
    server: SpinTestServer,
):
    owner = await _create_seed_user()
    approved_slv_id = await _seed_store_listing(server)
    approved = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": approved_slv_id}
    )
    assert approved is not None
    pending = await prisma.models.StoreListingVersion.prisma().create(
        data={
            "version": approved.version + 1,
            "agentGraphId": approved.agentGraphId,
            "agentGraphVersion": approved.agentGraphVersion,
            "name": approved.name,
            "subHeading": approved.subHeading,
            "videoUrl": approved.videoUrl,
            "agentOutputDemoUrl": approved.agentOutputDemoUrl,
            "imageUrls": approved.imageUrls,
            "description": approved.description,
            "instructions": approved.instructions,
            "categories": approved.categories,
            "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
            "storeListingId": approved.storeListingId,
            "organizationId": approved.organizationId,
            "teamId": approved.teamId,
        }
    )

    with pytest.raises(experts_db.FirstJobUnavailableError):
        await experts_db.create_raised_expert(
            owner.id, "Otto", None, None, attachments=_marketplace_workflow(pending.id)
        )

    assert await experts_db.list_experts(owner.id) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_persists_weekly_budget(server: SpinTestServer):
    owner = await _create_seed_user()
    raised = await experts_db.create_raised_expert(
        owner.id,
        name="Otto",
        role=None,
        voice_preferences=None,
        weekly_budget=250,
    )
    row = await prisma.models.Expert.prisma().find_unique(
        where={"id": raised.expert.id}
    )
    assert row is not None
    assert row.weeklyBudget == 250
    assert raised.expert.weekly_budget == 250


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_omitted_weekly_budget_uses_platform_default(
    server: SpinTestServer,
):
    owner = await _create_seed_user()
    raised = await experts_db.create_raised_expert(
        owner.id, name="Otto", role=None, voice_preferences=None
    )
    row = await prisma.models.Expert.prisma().find_unique(
        where={"id": raised.expert.id}
    )
    assert row is not None
    assert row.weeklyBudget is None
    assert raised.expert.weekly_budget == scheduling.effective_weekly_budget(row)


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_attaches_library_workflow(server: SpinTestServer):
    owner = await _create_seed_user()
    slv_id = await _seed_store_listing(server)
    library_agent = await library_db.add_store_agent_to_library(slv_id, owner.id)

    raised = await experts_db.create_raised_expert(
        owner.id,
        name="Nova",
        role=None,
        voice_preferences=None,
        attachments=_library_workflow(library_agent.id),
    )

    assert raised.failed_attachments == []
    assert len(raised.expert.workflows) == 1
    assert raised.expert.workflows[0].library_agent_id == library_agent.id


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_rejects_other_users_library_workflow(
    server: SpinTestServer, other_user
):
    owner = await _create_seed_user()
    slv_id = await _seed_store_listing(server)
    library_agent = await library_db.add_store_agent_to_library(slv_id, other_user.id)

    with pytest.raises(experts_db.FirstJobUnavailableError):
        await experts_db.create_raised_expert(
            owner.id,
            "Otto",
            None,
            None,
            attachments=_library_workflow(library_agent.id),
        )
    assert await experts_db.list_experts(owner.id) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_attaches_library_skill(server: SpinTestServer):
    owner = await _create_seed_user()
    skill = SimpleNamespace(name="oauth_flow")
    with (
        patch.object(
            experts_db.raise_attachments,
            "get_default_skill_with_body",
            return_value=None,
        ),
        patch.object(
            experts_db.raise_attachments,
            "read_user_skill_with_body",
            new_callable=AsyncMock,
            return_value=skill,
        ),
    ):
        raised = await experts_db.create_raised_expert(
            owner.id,
            name="Nova",
            role=None,
            voice_preferences=None,
            attachments=_library_skill("oauth_flow"),
        )
    assert raised.expert.skills == ["oauth_flow"]
    assert raised.failed_attachments == []


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_rejects_missing_library_skill(server: SpinTestServer):
    owner = await _create_seed_user()
    with (
        patch.object(
            experts_db.raise_attachments,
            "get_default_skill_with_body",
            return_value=None,
        ),
        patch.object(
            experts_db.raise_attachments,
            "read_user_skill_with_body",
            new_callable=AsyncMock,
            return_value=None,
        ),
        pytest.raises(experts_db.FirstJobUnavailableError),
    ):
        await experts_db.create_raised_expert(
            owner.id,
            "Otto",
            None,
            None,
            attachments=_library_skill("missing_skill"),
        )
    assert await experts_db.list_experts(owner.id) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_installs_a_marketplace_skill(
    server: SpinTestServer, hub_listing
):
    owner = await _create_seed_user()

    with _patch_skills_path(_FakeWorkspaceManager()):
        raised = await experts_db.create_raised_expert(
            owner.id,
            name="Nova",
            role=None,
            voice_preferences=None,
            attachments=_marketplace_skill(hub_listing.slug),
        )
        installed = await read_user_skill_with_body(
            owner.id, hub_listing.slug, expert_id=raised.expert.id
        )

    assert raised.expert.skills == [hub_listing.slug]
    assert raised.expert.workflows == []
    assert raised.failed_attachments == []
    assert installed is not None
    assert installed.description == f"{hub_listing.slug} description"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("explicit", [False, True])
async def test_raise_expert_in_an_area_starts_with_its_skills_and_a_profile_from_its_name(
    server: SpinTestServer, hub_listing, explicit: bool
):
    """The whole of an area-first create: a name and an area go in, and the
    expert that comes out has the area's skill installed and the job its name
    suggests."""
    owner = await _create_seed_user()
    # The area's starter skills are its most installed, and this database
    # holds other tests' listings too.
    await prisma.models.SkillListing.prisma().update(
        where={"id": hub_listing.id}, data={"installCount": 1_000_000}
    )
    drafted = DraftedProfile(
        job_title="Copy Editor",
        tagline="Edits your drafts until they read cleanly.",
        identity="You are Red Pen, an AI Expert for copy editing.",
    )

    with (
        _patch_skills_path(_FakeWorkspaceManager()),
        patch.object(
            experts_db.raise_profile,
            "draft_profile",
            new_callable=AsyncMock,
            return_value=drafted,
        ) as draft,
    ):
        raised = await experts_db.create_raised_expert(
            owner.id,
            name="Red Pen",
            role="Writer",
            voice_preferences=None,
            category="content",
            attachments=_marketplace_skill(hub_listing.slug) if explicit else None,
        )
        installed = await read_user_skill_with_body(
            owner.id, hub_listing.slug, expert_id=raised.expert.id
        )

    assert raised.expert.skills[0] == hub_listing.slug
    assert raised.expert.skills.count(hub_listing.slug) == 1
    assert installed is not None
    listing = await prisma.models.SkillListing.prisma().find_unique_or_raise(
        where={"id": hub_listing.id}
    )
    assert listing.installCount == 1_000_000 + int(explicit)
    assert raised.expert.categories == ["content"]
    assert raised.expert.job_title == "Copy Editor"
    assert raised.expert.tagline == "Edits your drafts until they read cleanly."
    assert raised.expert.identity == "You are Red Pen, an AI Expert for copy editing."
    name, category, starters = draft.await_args.args
    assert (name, category) == ("Red Pen", "content")
    assert starters[0].slug == hub_listing.slug


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_in_an_area_keeps_the_about_it_was_given(
    server: SpinTestServer,
):
    owner = await _create_seed_user()

    with (
        _patch_skills_path(_FakeWorkspaceManager()),
        patch.object(
            experts_db.raise_profile, "draft_profile", new_callable=AsyncMock
        ) as draft,
    ):
        raised = await experts_db.create_raised_expert(
            owner.id,
            name="Red Pen",
            role=None,
            voice_preferences=None,
            about="Edits my newsletter every Friday.",
            category="general",
        )

    draft.assert_not_awaited()
    assert raised.expert.identity == "Edits my newsletter every Friday."
    assert raised.expert.categories == []


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_in_an_area_keeps_the_default_identity_when_no_profile_comes(
    server: SpinTestServer,
):
    owner = await _create_seed_user()

    with (
        _patch_skills_path(_FakeWorkspaceManager()),
        patch.object(
            experts_db.raise_profile,
            "draft_profile",
            new_callable=AsyncMock,
            return_value=None,
        ),
    ):
        raised = await experts_db.create_raised_expert(
            owner.id,
            name="Nova",
            role=None,
            voice_preferences=None,
            category="general",
        )

    assert raised.expert.identity == experts_db.raised_identity("Nova")
    assert raised.expert.job_title is None


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_keeps_its_skills_if_the_profile_write_fails(
    server: SpinTestServer,
    hub_listing,
):
    owner = await _create_seed_user()
    await prisma.models.SkillListing.prisma().update(
        where={"id": hub_listing.id}, data={"installCount": 1_000_000}
    )
    drafted = DraftedProfile(
        job_title="Copy Editor", tagline="Edits drafts.", identity="Edit drafts."
    )

    with (
        _patch_skills_path(_FakeWorkspaceManager()),
        patch.object(experts_db.raise_profile, "draft_profile", return_value=drafted),
        patch(
            "prisma.actions.ExpertActions.update_many",
            side_effect=prisma.errors.PrismaError("Profile write failed"),
        ),
    ):
        raised = await experts_db.create_raised_expert(
            owner.id, "Red Pen", None, None, category="content"
        )
        installed = await read_user_skill_with_body(
            owner.id, hub_listing.slug, expert_id=raised.expert.id
        )

    assert raised.expert.identity == experts_db.raised_identity("Red Pen")
    assert hub_listing.slug in raised.expert.skills
    assert installed is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_keeps_instructions_edited_during_the_profile_draft(
    server: SpinTestServer,
):
    owner = await _create_seed_user()
    instructions = "Edit only my newsletter."

    async def draft_profile(*args) -> DraftedProfile:
        await prisma.models.Expert.prisma().update_many(
            where={"ownerUserId": owner.id}, data={"identity": instructions}
        )
        return DraftedProfile(
            job_title="Copy Editor",
            tagline="Edits your drafts.",
            identity="You are Red Pen, an AI Expert for copy editing.",
        )

    with (
        _patch_skills_path(_FakeWorkspaceManager()),
        patch.object(experts_db.raise_profile, "draft_profile", draft_profile),
    ):
        raised = await experts_db.create_raised_expert(
            owner.id, "Red Pen", None, None, category="content"
        )

    assert raised.expert.identity == instructions
    stored = await experts_db.get_expert(owner.id, raised.expert.id)
    assert stored is not None
    assert stored.identity == instructions


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_succeeds_if_a_starter_skill_is_delisted(
    server: SpinTestServer,
    hub_listing,
):
    owner = await _create_seed_user()
    await prisma.models.SkillListing.prisma().update(
        where={"id": hub_listing.id}, data={"installCount": 1_000_000}
    )
    starters = await experts_db.starter_skills.starter_skills("content")
    assert starters[0].slug == hub_listing.slug
    await prisma.models.SkillListingVersion.prisma().update_many(
        where={"skillListingId": hub_listing.id}, data={"isAvailable": False}
    )

    with (
        _patch_skills_path(_FakeWorkspaceManager()),
        patch.object(
            experts_db.starter_skills, "starter_skills", return_value=starters
        ),
    ):
        raised = await experts_db.create_raised_expert(
            owner.id, "Red Pen", None, None, category="content", about="Edit drafts."
        )

    assert hub_listing.slug not in raised.expert.skills
    assert any(
        failure.id == hub_listing.slug and failure.reason == "unavailable"
        for failure in raised.failed_attachments
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_rejects_a_marketplace_skill_that_is_not_listed(
    server: SpinTestServer,
):
    owner = await _create_seed_user()

    with pytest.raises(experts_db.FirstJobUnavailableError):
        await experts_db.create_raised_expert(
            owner.id,
            name="Nova",
            role=None,
            voice_preferences=None,
            attachments=_marketplace_skill("no-such-skill"),
        )
    assert await experts_db.list_experts(owner.id) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_a_failed_marketplace_skill_install_leaves_no_name_on_the_row(
    server: SpinTestServer, hub_listing, monkeypatch
):
    owner = await _create_seed_user()
    install = AsyncMock(side_effect=RuntimeError("storage down"))
    monkeypatch.setattr(
        raise_attachments.skill_db, "install_marketplace_skill", install
    )

    raised = await experts_db.create_raised_expert(
        owner.id,
        name="Nova",
        role=None,
        voice_preferences=None,
        attachments=_marketplace_skill(hub_listing.slug),
    )

    install.assert_awaited_once()
    assert raised.expert.skills == []
    assert [f.reason for f in raised.failed_attachments] == ["installation_failed"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_failed_hub_install_keeps_the_library_skill_of_the_same_slug(
    server: SpinTestServer, hub_listing, monkeypatch
):
    """The picker can attach one slug from both halves; the two differ only by
    source, so the failed Hub install must not take the library copy with it."""
    owner = await _create_seed_user()
    monkeypatch.setattr(
        raise_attachments.skill_db,
        "install_marketplace_skill",
        AsyncMock(side_effect=RuntimeError("storage down")),
    )
    with _patch_skills_path(_FakeWorkspaceManager()):
        await store_user_skill(
            owner.id,
            name=hub_listing.slug,
            description="My own playbook",
            body="Review each draft for spelling.",
        )
        raised = await experts_db.create_raised_expert(
            owner.id,
            name="Nova",
            role=None,
            voice_preferences=None,
            attachments=_marketplace_skill(hub_listing.slug)
            + _library_skill(hub_listing.slug),
        )
        installed = await read_user_skill_with_body(
            owner.id, hub_listing.slug, expert_id=raised.expert.id
        )

    assert raised.expert.skills == [hub_listing.slug]
    assert installed is not None
    assert installed.description == "My own playbook"
    assert [(f.source, f.reason) for f in raised.failed_attachments] == [
        ("marketplace", "installation_failed")
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_enforces_active_expert_cap(server: SpinTestServer):
    owner = await _create_seed_user()
    await prisma.models.Expert.prisma().create_many(
        data=[
            {
                "ownerUserId": owner.id,
                "name": f"Filler {i}",
                "role": "",
                "identity": f"I'm Filler {i}.",
            }
            for i in range(experts_db.ACTIVE_EXPERT_LIMIT)
        ]
    )

    with pytest.raises(experts_db.ExpertLimitExceededError):
        await experts_db.create_raised_expert(owner.id, "One Too Many", None, None)

    filler = await prisma.models.Expert.prisma().find_first(
        where={"ownerUserId": owner.id}
    )
    assert filler is not None
    await experts_db.archive_expert(owner.id, filler.id)

    raised = await experts_db.create_raised_expert(owner.id, "Fits Now", None, None)
    assert raised.expert.name == "Fits Now"


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_serializes_concurrent_cap_checks(server: SpinTestServer):
    owner = await _create_seed_user()
    await prisma.models.Expert.prisma().create_many(
        data=[
            {
                "ownerUserId": owner.id,
                "name": f"Filler {i}",
                "role": "",
                "identity": f"I'm Filler {i}.",
            }
            for i in range(experts_db.ACTIVE_EXPERT_LIMIT - 1)
        ]
    )

    results = await asyncio.gather(
        experts_db.create_raised_expert(owner.id, "Alpha", None, None),
        experts_db.create_raised_expert(owner.id, "Beta", None, None),
        return_exceptions=True,
    )

    assert sum(not isinstance(result, BaseException) for result in results) == 1
    assert (
        sum(
            isinstance(result, experts_db.ExpertLimitExceededError)
            for result in results
        )
        == 1
    )
    assert (
        await prisma.models.Expert.prisma().count(
            where={
                "ownerUserId": owner.id,
                "isTemplate": False,
                "isArchived": False,
            }
        )
        == experts_db.ACTIVE_EXPERT_LIMIT
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_locks_are_independent_per_owner(server: SpinTestServer):
    first_owner = await _create_seed_user()
    second_owner = await _create_seed_user()
    first_lock_acquired = asyncio.Event()
    second_lock_acquired = asyncio.Event()
    release_first = asyncio.Event()
    lock_creation = experts_db._lock_expert_creation

    async def lock_and_hold_first(tx: prisma.Prisma, user_id: str) -> None:
        await lock_creation(tx, user_id)
        if user_id == first_owner.id:
            first_lock_acquired.set()
            await release_first.wait()
        elif user_id == second_owner.id:
            second_lock_acquired.set()

    with patch.object(experts_db, "_lock_expert_creation", new=lock_and_hold_first):
        first = asyncio.create_task(
            experts_db.create_raised_expert(first_owner.id, "Alpha", None, None)
        )
        await asyncio.wait_for(first_lock_acquired.wait(), timeout=5)
        second = asyncio.create_task(
            experts_db.create_raised_expert(second_owner.id, "Beta", None, None)
        )
        try:
            await asyncio.wait_for(second_lock_acquired.wait(), timeout=5)
        finally:
            release_first.set()
        first_result, second_result = await asyncio.gather(first, second)

    assert first_result.expert.name == "Alpha"
    assert second_result.expert.name == "Beta"


@pytest.mark.asyncio(loop_scope="session")
async def test_raise_expert_enforces_lifetime_cap(server: SpinTestServer):
    owner = await _create_seed_user()
    await prisma.models.Expert.prisma().create_many(
        data=[
            {
                "ownerUserId": owner.id,
                "name": f"Archived {i}",
                "role": "",
                "identity": f"I'm Archived {i}.",
                "isArchived": True,
            }
            for i in range(experts_db.LIFETIME_RAISED_EXPERT_LIMIT)
        ]
    )

    with pytest.raises(experts_db.RaisedExpertLifetimeLimitExceededError):
        await experts_db.create_raised_expert(owner.id, "One Too Many", None, None)


@pytest.mark.asyncio(loop_scope="session")
async def test_hired_experts_do_not_consume_raised_lifetime_cap(
    server: SpinTestServer,
):
    owner = await _create_seed_user()
    template = await _seed_template(name="Maria", preload_listings=[])
    await experts_db.hire_expert(owner.id, template.id, None)

    with patch.object(experts_db, "LIFETIME_RAISED_EXPERT_LIMIT", 1):
        raised = await experts_db.create_raised_expert(owner.id, "Nova", None, None)

    assert raised.expert.source_template_id is None


@pytest.mark.asyncio(loop_scope="session")
async def test_rehire_after_archive_revives_expert(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)

    revived = await experts_db.hire_expert(test_user.id, template.id, None)

    assert revived.expert.id == hired.expert.id
    assert not revived.expert.is_archived
    assert hired.expert.id in {
        e.id for e in await experts_db.list_experts(test_user.id)
    }


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("failing", ["the workspace", "the triggers"])
async def test_a_rehire_that_fails_leaves_the_expert_archived_and_can_be_retried(
    server: SpinTestServer, test_user, failing: str
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)
    broken, error, refusal = {
        "the workspace": (
            (experts_db, "resolve_private_expert_tenancy"),
            experts_db.ExpertPrivateTenancyNotFoundError(hired.expert.id),
            experts_db.ExpertPrivateTenancyNotFoundError,
        ),
        "the triggers": (
            (scheduling, "reattach_expert_triggers"),
            RuntimeError("scheduler unavailable"),
            experts_db.ExpertHireUnavailableError,
        ),
    }[failing]

    with patch.object(*broken, new=AsyncMock(side_effect=error)):
        with pytest.raises(refusal):
            await experts_db.hire_expert(test_user.id, template.id, None)

    row = await prisma.models.Expert.prisma().find_unique_or_raise(
        where={"id": hired.expert.id}
    )
    assert row.isArchived and row.schedulesPausedAt is not None
    assert await experts_db.list_experts(test_user.id) == []

    again = await experts_db.hire_expert(test_user.id, template.id, None)
    assert again.expert.id == hired.expert.id
    row = await prisma.models.Expert.prisma().find_unique_or_raise(
        where={"id": hired.expert.id}
    )
    assert not row.isArchived and row.schedulesPausedAt is None


@pytest.mark.asyncio(loop_scope="session")
async def test_rehire_archived_expert_respects_active_cap(server: SpinTestServer):
    owner = await _create_seed_user()
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(owner.id, template.id, None)
    await experts_db.archive_expert(owner.id, hired.expert.id)
    await prisma.models.Expert.prisma().create_many(
        data=[
            {
                "ownerUserId": owner.id,
                "name": f"Filler {i}",
                "role": "",
                "identity": f"I'm Filler {i}.",
            }
            for i in range(experts_db.ACTIVE_EXPERT_LIMIT)
        ]
    )

    with pytest.raises(experts_db.ExpertLimitExceededError):
        await experts_db.hire_expert(owner.id, template.id, None)

    archived = await prisma.models.Expert.prisma().find_unique(
        where={"id": hired.expert.id}
    )
    assert archived is not None
    assert archived.isArchived


@pytest.mark.asyncio(loop_scope="session")
async def test_list_expert_identities_is_lightweight_and_includes_archived(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    active_template = await _seed_template(name="Max", preload_listings=[])
    active_hired = await experts_db.hire_expert(test_user.id, active_template.id, None)
    other_hired = await experts_db.hire_expert(other_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)

    with (
        patch.object(experts_db, "_latest_runs", new_callable=AsyncMock) as latest_runs,
        patch.object(
            experts_db, "_weekly_spends", new_callable=AsyncMock
        ) as weekly_spend,
    ):
        identities = await experts_db.list_expert_identities(test_user.id)

    identity_ids = {item.id for item in identities}
    identity = next(item for item in identities if item.id == hired.expert.id)
    assert identity.name == hired.expert.name
    assert identity.color == hired.expert.color
    assert identity.is_archived is True
    active_identity = next(
        item for item in identities if item.id == active_hired.expert.id
    )
    assert active_identity.is_archived is False
    # The sidebar lists an expert added in the last week before their first
    # chat, so the join time has to come back, as an aware UTC time.
    assert active_identity.created_at is not None
    assert active_identity.created_at.utcoffset() is not None
    assert template.id not in identity_ids
    assert active_template.id not in identity_ids
    assert other_hired.expert.id not in identity_ids
    latest_runs.assert_not_awaited()
    weekly_spend.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_list_experts_reads_weekly_spend_for_each_expert(
    server: SpinTestServer, test_user
):
    hired = [
        await experts_db.hire_expert(
            test_user.id,
            (await _seed_template(name=f"Expert{i}", preload_listings=[])).id,
            None,
        )
        for i in range(3)
    ]
    spends = {h.expert.id: (i + 1) * 100 for i, h in enumerate(hired)}

    with patch.object(
        experts_db,
        "_weekly_spends",
        new=AsyncMock(return_value=spends),
    ):
        experts = await experts_db.list_experts(test_user.id)

    assert {e.id: e.weekly_spend for e in experts if e.id in spends} == spends


@pytest.mark.asyncio(loop_scope="session")
async def test_list_experts_defaults_a_missing_spend_entry_to_zero(
    server: SpinTestServer, test_user
):
    """A spend read that degraded to a missing key must not break the roster."""
    hired = [
        await experts_db.hire_expert(
            test_user.id,
            (await _seed_template(name=f"Gap{i}", preload_listings=[])).id,
            None,
        )
        for i in range(2)
    ]
    present, missing = hired[0].expert.id, hired[1].expert.id

    with patch.object(
        experts_db,
        "_weekly_spends",
        new=AsyncMock(return_value={present: 700}),
    ):
        experts = await experts_db.list_experts(test_user.id)

    by_id = {e.id: e.weekly_spend for e in experts}
    assert by_id[present] == 700
    assert by_id[missing] == 0


@pytest.mark.asyncio(loop_scope="session")
async def test_list_experts_with_metrics_false_skips_run_and_spend_lookups(
    server: SpinTestServer, test_user
):
    """The copilot team-context roster only reads name/role/id/workflow
    names — ``with_metrics=False`` lets it skip the AgentGraphExecution
    query and per-expert Redis reads that ``with_metrics=True`` callers
    (team page, briefing) still need, while leaving every field the roster
    actually renders unchanged."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with (
        patch.object(experts_db, "_latest_runs", new_callable=AsyncMock) as latest_runs,
        patch.object(
            experts_db, "_weekly_spends", new_callable=AsyncMock
        ) as weekly_spend,
    ):
        experts = await experts_db.list_experts(test_user.id, with_metrics=False)

    latest_runs.assert_not_awaited()
    weekly_spend.assert_not_awaited()
    me = next(e for e in experts if e.id == hired.expert.id)
    assert me.name == hired.expert.name
    assert me.role == hired.expert.role
    assert [w.name for w in me.workflows] == [w.name for w in hired.expert.workflows]
    assert me.last_run_at is None
    assert me.last_run_status is None
    assert me.weekly_spend == 0


def test_expert_identity_projection_columns_exist_in_schema():
    """Guard the hand-written projection in ``list_expert_identities``.

    The raw SQL aliases physical column names, so a ``schema.prisma`` rename
    would otherwise only surface as a runtime query error.
    """
    schema = (Path(__file__).parents[4] / "schema.prisma").read_text()
    model = re.search(r"^model Expert \{(.*?)^\}", schema, re.S | re.M)
    assert model is not None, "Expert model not found in schema.prisma"
    fields = set(re.findall(r"^\s{2}(\w+)", model.group(1), re.M))
    assert {
        "id",
        "name",
        "avatarUrl",
        "color",
        "role",
        "jobTitle",
        "isArchived",
        "autopilotMode",
        "createdAt",
    } <= fields
    assert {"ownerUserId", "isTemplate"} <= fields


@pytest.mark.asyncio
async def test_weekly_spends_degrades_an_unexpected_read_failure_to_zero():
    async def read(expert_id: str) -> int:
        if expert_id == "expert-bad":
            raise RuntimeError("redis read failed")
        return 125

    with patch.object(experts_db, "get_weekly_spend", side_effect=read):
        spends = await experts_db._weekly_spends(["expert-ok", "expert-bad"])

    assert spends == {"expert-ok": 125, "expert-bad": 0}


@pytest.mark.asyncio
async def test_weekly_spends_limits_concurrent_reads():
    active_reads = 0
    peak_reads = 0

    async def read(_: str) -> int:
        nonlocal active_reads, peak_reads
        active_reads += 1
        peak_reads = max(peak_reads, active_reads)
        await asyncio.sleep(0)
        active_reads -= 1
        return 125

    expert_ids = [f"expert-{index}" for index in range(25)]
    with patch.object(experts_db, "get_weekly_spend", side_effect=read):
        spends = await experts_db._weekly_spends(expert_ids)

    assert peak_reads == experts_db._WEEKLY_SPEND_READ_CONCURRENCY
    assert spends == {expert_id: 125 for expert_id in expert_ids}


@pytest.mark.asyncio(loop_scope="session")
async def test_owns_active_expert_scopes_owner_and_archive_state(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    assert await experts_db.owns_active_expert(test_user.id, hired.expert.id)
    assert not await experts_db.owns_active_expert(test_user.id, template.id)
    assert not await experts_db.owns_active_expert(other_user.id, hired.expert.id)

    await experts_db.archive_expert(test_user.id, hired.expert.id)
    assert not await experts_db.owns_active_expert(test_user.id, hired.expert.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_owns_private_active_expert_adds_the_visibility_filter(
    server: SpinTestServer, test_user, other_user
):
    """The gate on the per-expert resource routes. A TEAM/ORG expert resolves
    to no grants on the chat side, so writing its folder would mutate an
    expert nothing can read — which is the whole delta from
    ``owns_active_expert``."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    assert await experts_db.owns_private_active_expert(test_user.id, hired.expert.id)
    assert not await experts_db.owns_private_active_expert(
        other_user.id, hired.expert.id
    )
    assert not await experts_db.owns_private_active_expert(test_user.id, template.id)

    for shared in (
        prisma.enums.ResourceVisibility.TEAM,
        prisma.enums.ResourceVisibility.ORG,
    ):
        await prisma.models.Expert.prisma().update(
            where={"id": hired.expert.id}, data={"visibility": shared}
        )
        assert not await experts_db.owns_active_expert(test_user.id, hired.expert.id)
        assert not await experts_db.owns_private_active_expert(
            test_user.id, hired.expert.id
        )

    await prisma.models.Expert.prisma().update(
        where={"id": hired.expert.id},
        data={"visibility": prisma.enums.ResourceVisibility.PRIVATE},
    )
    await experts_db.archive_expert(test_user.id, hired.expert.id)
    assert not await experts_db.owns_private_active_expert(
        test_user.id, hired.expert.id
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_archive_expert_rejects_cross_user(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.archive_expert(other_user.id, hired.expert.id)

    assert await experts_db.owns_active_expert(test_user.id, hired.expert.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_on_archived_expert_raises(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.install_workflow(
            test_user.id, hired.expert.id, store_listing_version_id=slv_id
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_installs_preloads_into_library(server: SpinTestServer, test_user):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    result = await experts_db.hire_expert(test_user.id, template.id, None)
    wf = result.expert.workflows[0]
    assert wf.library_agent_id is not None
    assert wf.store_listing_version_id == slv_id
    assert result.expert.setup_status == "ready"


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_reports_failed_preload_without_sinking_hire(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    with patch.object(
        experts_db.library_db,
        "add_store_agent_to_library",
        new_callable=AsyncMock,
        side_effect=RuntimeError("install exploded"),
    ):
        result = await experts_db.hire_expert(test_user.id, template.id, None)
    assert not result.expert.is_template
    assert result.expert.workflows == []
    assert result.expert.setup_status == "failed"
    assert len(result.expert.setup_failures) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_get_expert_scopes_by_owner(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    assert await experts_db.get_expert(test_user.id, template.id) is None
    assert await experts_db.get_expert(other_user.id, hired.expert.id) is None
    assert await experts_db.get_expert(test_user.id, hired.expert.id) is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_get_expert_excludes_archived_experts(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)

    assert await experts_db.get_expert(test_user.id, hired.expert.id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_get_expert_only_reads_private_owner_scope():
    find_first = AsyncMock(return_value=None)
    manager = SimpleNamespace(find_first=find_first)
    with patch.object(prisma.models.Expert, "prisma", return_value=manager):
        assert await experts_db.get_expert("owner-1", "shared-expert") is None

    find_first.assert_awaited_once_with(
        where={
            "id": "shared-expert",
            "ownerUserId": "owner-1",
            "isTemplate": False,
            "isArchived": False,
            "ownerType": prisma.enums.OwnerType.USER,
            "visibility": prisma.enums.ResourceVisibility.PRIVATE,
        },
        include=experts_db.WORKFLOW_INCLUDE,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_existing_non_private_hire_is_never_revived():
    """The reservation must fail closed on a non-PRIVATE existing row —
    no revive, no create."""
    shared = SimpleNamespace(
        id="shared-expert",
        ownerType=prisma.enums.OwnerType.USER,
        ownerUserId="owner-1",
        isTemplate=False,
        visibility=prisma.enums.ResourceVisibility.TEAM,
        isArchived=True,
    )
    tx = SimpleNamespace(
        execute_raw=AsyncMock(),
        expert=SimpleNamespace(
            find_first=AsyncMock(return_value=shared),
            update=AsyncMock(),
            create=AsyncMock(),
            count=AsyncMock(return_value=0),
        ),
    )

    @asynccontextmanager
    async def fake_transaction(*args, **kwargs):
        yield tx

    with (
        patch.object(experts_db, "transaction", fake_transaction),
        pytest.raises(experts_db.ExpertNotFoundError),
    ):
        await experts_db._reserve_hired_expert(
            "owner-1", "template-1", "personal-org", "personal-team", {}
        )

    tx.expert.update.assert_not_awaited()
    tx.expert.create.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_existing_private_hire_backfills_missing_scope():
    existing = SimpleNamespace(
        id="expert-1",
        ownerType=prisma.enums.OwnerType.USER,
        ownerUserId="owner-1",
        isTemplate=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        isArchived=False,
        organizationId=None,
        teamId=None,
    )
    updated = SimpleNamespace(
        **{
            **vars(existing),
            "organizationId": "personal-org",
            "teamId": "personal-team",
        }
    )
    tx = SimpleNamespace(
        execute_raw=AsyncMock(),
        expert=SimpleNamespace(
            find_first=AsyncMock(return_value=existing),
            update=AsyncMock(return_value=updated),
            create=AsyncMock(),
            count=AsyncMock(return_value=0),
        ),
    )

    @asynccontextmanager
    async def fake_transaction(*args, **kwargs):
        yield tx

    with patch.object(experts_db, "transaction", fake_transaction):
        row, state = await experts_db._reserve_hired_expert(
            "owner-1", "template-1", "personal-org", "personal-team", {}
        )

    assert row is updated
    assert state == "existing"
    tx.expert.update.assert_awaited_once_with(
        where={"id": "expert-1"},
        data={"organizationId": "personal-org", "teamId": "personal-team"},
        include=experts_db.WORKFLOW_INCLUDE,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_existing_private_hire_rejects_foreign_scope():
    existing = SimpleNamespace(
        id="expert-1",
        ownerType=prisma.enums.OwnerType.USER,
        ownerUserId="owner-1",
        isTemplate=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        isArchived=False,
        organizationId="other-org",
        teamId="other-team",
    )
    tx = SimpleNamespace(
        execute_raw=AsyncMock(),
        expert=SimpleNamespace(
            find_first=AsyncMock(return_value=existing),
            update=AsyncMock(),
            create=AsyncMock(),
            count=AsyncMock(return_value=0),
        ),
    )

    @asynccontextmanager
    async def fake_transaction(*args, **kwargs):
        yield tx

    with (
        patch.object(experts_db, "transaction", fake_transaction),
        pytest.raises(experts_db.ExpertPrivateTenancyNotFoundError),
    ):
        await experts_db._reserve_hired_expert(
            "owner-1", "template-1", "personal-org", "personal-team", {}
        )

    tx.expert.update.assert_not_awaited()
    tx.expert.create.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_create_raised_expert_row_persists_exact_scope():
    created = SimpleNamespace(id="expert-1")
    tx = SimpleNamespace(
        execute_raw=AsyncMock(),
        expert=SimpleNamespace(
            count=AsyncMock(side_effect=[0, 0]),
            create=AsyncMock(return_value=created),
        ),
    )

    @asynccontextmanager
    async def fake_transaction(*args, **kwargs):
        yield tx

    with patch.object(experts_db, "transaction", fake_transaction):
        result = await experts_db._create_raised_expert_row(
            "owner-1",
            "Otto",
            "Operator",
            "Direct",
            organization_id="personal-org",
            team_id="personal-team",
            avatar_url=None,
            color=None,
            about=None,
        )

    assert result is created
    create_call = tx.expert.create.await_args.kwargs
    assert create_call["data"]["organizationId"] == "personal-org"
    assert create_call["data"]["teamId"] == "personal-team"


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_existing_team_expert_fails_closed():
    template = SimpleNamespace(
        id="template-1",
        isTemplate=True,
        name="Maria",
        avatarUrl=None,
        color="",
        role="Marketing Specialist",
        jobTitle=None,
        tagline=None,
        bio=None,
        skills=[],
        categories=[],
        identity="You are Maria.",
        voicePreferences=None,
        boundaries=None,
        toolProfile=None,
        isDraft=False,
        accessFlag=None,
        Workflows=[],
    )
    shared = SimpleNamespace(
        id="shared-expert",
        ownerType=prisma.enums.OwnerType.USER,
        ownerUserId="owner-1",
        isTemplate=False,
        visibility=prisma.enums.ResourceVisibility.TEAM,
        isArchived=False,
    )
    expert_client = SimpleNamespace(find_first=AsyncMock(return_value=template))
    tx = SimpleNamespace(
        execute_raw=AsyncMock(),
        expert=SimpleNamespace(
            find_first=AsyncMock(return_value=shared),
            update=AsyncMock(),
            create=AsyncMock(),
            count=AsyncMock(return_value=0),
        ),
    )

    @asynccontextmanager
    async def fake_transaction(*args, **kwargs):
        yield tx

    with (
        patch.object(prisma.models.Expert, "prisma", return_value=expert_client),
        patch.object(experts_db, "transaction", fake_transaction),
        patch.object(
            experts_db,
            "resolve_expert_creation_scope",
            new=AsyncMock(return_value=("personal-org", "personal-team")),
        ),
        pytest.raises(experts_db.ExpertNotFoundError) as exc_info,
    ):
        await experts_db.hire_expert("owner-1", "template-1", None)

    assert exc_info.value.expert_id == "shared-expert"
    tx.expert.create.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_raced_org_expert_fails_closed():
    """Losing the create race to a row that is (now) non-PRIVATE must fail
    closed on the retry instead of returning the shared row."""
    template = SimpleNamespace(
        id="template-1",
        isTemplate=True,
        name="Maria",
        avatarUrl=None,
        color="",
        role="Marketing Specialist",
        jobTitle=None,
        tagline=None,
        bio=None,
        skills=[],
        categories=[],
        identity="You are Maria.",
        voicePreferences=None,
        boundaries=None,
        toolProfile=None,
        isDraft=False,
        accessFlag=None,
        Workflows=[],
    )
    raced = SimpleNamespace(
        id="shared-expert",
        ownerType=prisma.enums.OwnerType.USER,
        ownerUserId="owner-1",
        isTemplate=False,
        visibility=prisma.enums.ResourceVisibility.ORG,
        isArchived=False,
    )
    expert_client = SimpleNamespace(find_first=AsyncMock(return_value=template))
    tx = SimpleNamespace(
        execute_raw=AsyncMock(),
        expert=SimpleNamespace(
            # First reservation: no existing row → create races and loses.
            # Retry reservation: the winner's row is found — and is shared.
            find_first=AsyncMock(side_effect=[None, raced]),
            update=AsyncMock(),
            create=AsyncMock(side_effect=prisma.errors.UniqueViolationError({})),
            count=AsyncMock(return_value=0),
        ),
    )

    @asynccontextmanager
    async def fake_transaction(*args, **kwargs):
        yield tx

    with (
        patch.object(prisma.models.Expert, "prisma", return_value=expert_client),
        patch.object(experts_db, "transaction", fake_transaction),
        patch.object(
            experts_db,
            "resolve_expert_creation_scope",
            new=AsyncMock(return_value=("personal-org", "personal-team")),
        ),
        pytest.raises(experts_db.ExpertNotFoundError) as exc_info,
    ):
        await experts_db.hire_expert("owner-1", "template-1", None)

    assert exc_info.value.expert_id == "shared-expert"
    tx.expert.create.assert_awaited_once()


@pytest.mark.asyncio(loop_scope="session")
async def test_rehire_missing_private_tenancy_rolls_back_to_archived():
    """The reservation unarchives in-transaction; a missing personal
    workspace must roll the row back to archived and surface as retryable —
    never return a revived expert without a workspace."""
    row = SimpleNamespace(
        id="expert-1",
        ownerType=prisma.enums.OwnerType.USER,
        ownerUserId="owner-1",
        isArchived=False,
        organizationId=None,
        teamId=None,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
    )
    expert_client = SimpleNamespace(
        update_many=AsyncMock(),
        find_unique=AsyncMock(),
        find_first=AsyncMock(return_value=row),
    )
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=expert_client),
        patch.object(
            experts_db,
            "get_user_default_team",
            new=AsyncMock(return_value=(None, None)),
        ),
        patch.object(
            scheduling, "resume_expert_schedules", new_callable=AsyncMock
        ) as resume,
        patch.object(
            scheduling, "reattach_expert_triggers", new_callable=AsyncMock
        ) as reattach,
        patch.object(
            scheduling, "pause_expert_schedules", new_callable=AsyncMock
        ) as pause,
        patch.object(
            scheduling, "detach_expert_triggers", new_callable=AsyncMock
        ) as detach,
        pytest.raises(experts_db.ExpertPrivateTenancyNotFoundError),
    ):
        await experts_db._resume_revived_hire(row)

    resume.assert_not_awaited()
    reattach.assert_not_awaited()
    pause.assert_awaited_once_with(
        "owner-1", "expert-1", reason="Expert re-hire did not complete"
    )
    expert_client.update_many.assert_awaited_once_with(
        where={"id": "expert-1", **owned_rows_where("owner-1")},
        data={"isArchived": True},
    )
    detach.assert_awaited_once_with("owner-1", "expert-1")


@pytest.mark.asyncio(loop_scope="session")
async def test_rehire_reattach_failure_restores_archived_state():
    row = SimpleNamespace(
        id="expert-1",
        ownerType=prisma.enums.OwnerType.USER,
        ownerUserId="owner-1",
        isArchived=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
    )
    expert_client = SimpleNamespace(update_many=AsyncMock(), find_unique=AsyncMock())
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=expert_client),
        # The revived hire still works in the workspace saved on it.
        patch.object(
            experts_db,
            "resolve_private_expert_tenancy",
            new=AsyncMock(return_value=("personal-org", "personal-team")),
        ),
        patch.object(
            scheduling,
            "resume_expert_schedules",
            new=AsyncMock(return_value=True),
        ),
        patch.object(
            scheduling,
            "reattach_expert_triggers",
            new=AsyncMock(side_effect=RuntimeError("scheduler unavailable")),
        ),
        patch.object(
            scheduling, "pause_expert_schedules", new_callable=AsyncMock
        ) as pause,
        patch.object(
            scheduling, "detach_expert_triggers", new_callable=AsyncMock
        ) as detach,
        pytest.raises(experts_db.ExpertHireUnavailableError) as exc_info,
    ):
        await experts_db._resume_revived_hire(row)

    assert exc_info.value.expert_id == "expert-1"
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    expert_client.update_many.assert_awaited_once_with(
        where={"id": "expert-1", **owned_rows_where("owner-1")},
        data={"isArchived": True},
    )
    pause.assert_awaited_once_with(
        "owner-1", "expert-1", reason="Expert re-hire did not complete"
    )
    detach.assert_awaited_once_with("owner-1", "expert-1")


@pytest.mark.asyncio(loop_scope="session")
async def test_resolve_private_expert_tenancy_uses_saved_scope():
    find_first = AsyncMock(
        return_value=SimpleNamespace(
            id="expert-1",
            organizationId="business-org",
            teamId="business-team",
        )
    )
    manager = SimpleNamespace(find_first=find_first)
    lookup = AsyncMock(return_value=("business-org", "business-team"))

    with (
        patch.object(prisma.models.Expert, "prisma", return_value=manager),
        patch.object(experts_db, "get_user_default_team", lookup),
        patch.object(
            experts_db, "has_live_resource_access", new=AsyncMock(return_value=True)
        ) as access,
    ):
        result = await experts_db.resolve_private_expert_tenancy("owner-1", "expert-1")

    assert result == ("business-org", "business-team")
    find_first.assert_awaited_once_with(
        where={
            "id": "expert-1",
            "ownerUserId": "owner-1",
            "isTemplate": False,
            "isArchived": False,
            "ownerType": prisma.enums.OwnerType.USER,
            "visibility": prisma.enums.ResourceVisibility.PRIVATE,
        }
    )
    lookup.assert_not_awaited()
    access.assert_awaited_once_with(
        "owner-1", "business-org", "business-team", "execute"
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_resolve_private_expert_tenancy_rejects_unsupported_experts():
    find_first = AsyncMock(side_effect=[None, None, None, None, None])
    manager = SimpleNamespace(find_first=find_first)
    lookup = AsyncMock(return_value=("org-should-not-leak", "team-should-not-leak"))
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=manager),
        patch.object(experts_db, "get_user_default_team", lookup),
    ):
        for rejected_id in (
            "other-owners-expert",
            "template",
            "archived",
            "team-expert",
            "org-expert",
        ):
            with pytest.raises(experts_db.ExpertNotFoundError):
                await experts_db.resolve_private_expert_tenancy("attacker", rejected_id)

    lookup.assert_not_awaited()
    assert all(
        call.kwargs["where"]["ownerUserId"] == "attacker"
        and call.kwargs["where"]["isTemplate"] is False
        and call.kwargs["where"]["isArchived"] is False
        and call.kwargs["where"]["visibility"]
        == prisma.enums.ResourceVisibility.PRIVATE
        for call in find_first.await_args_list
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_resolve_private_expert_tenancy_fails_without_personal_org():
    manager = SimpleNamespace(
        find_first=AsyncMock(
            return_value=SimpleNamespace(
                id="expert-1", organizationId=None, teamId=None
            )
        )
    )
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=manager),
        patch.object(
            experts_db,
            "get_user_default_team",
            new_callable=AsyncMock,
            return_value=(None, None),
        ),
        pytest.raises(experts_db.ExpertPrivateTenancyNotFoundError),
    ):
        await experts_db.resolve_private_expert_tenancy("owner-1", "expert-1")


@pytest.mark.asyncio(loop_scope="session")
async def test_resolve_private_expert_tenancy_allows_missing_default_team():
    manager = SimpleNamespace(
        find_first=AsyncMock(
            return_value=SimpleNamespace(
                id="expert-1", organizationId="personal-org", teamId=None
            )
        )
    )
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=manager),
        patch.object(
            experts_db, "has_live_resource_access", new=AsyncMock(return_value=True)
        ),
        patch.object(
            experts_db,
            "get_user_default_team",
            new_callable=AsyncMock,
            return_value=("personal-org", None),
        ),
    ):
        assert await experts_db.resolve_private_expert_tenancy(
            "owner-1", "expert-1"
        ) == ("personal-org", None)


@pytest.mark.asyncio(loop_scope="session")
async def test_check_private_expert_reads_the_hire_and_its_owners_scope(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    check = await experts_db.check_private_expert(test_user.id, hired.expert.id)

    fresh = await experts_db.get_expert(
        test_user.id, hired.expert.id, include_workflows=False
    )
    assert fresh is not None
    identity_fields = {
        "id",
        "name",
        "role",
        "identity",
        "voice_preferences",
        "boundaries",
        "protected_soul_rules",
        "is_archived",
        "setup_status",
    }
    assert check.expert.model_dump(include=identity_fields) == fresh.model_dump(
        include=identity_fields
    )
    assert (
        check.organization_id,
        check.team_id,
    ) == await experts_db.resolve_private_expert_tenancy(test_user.id, hired.expert.id)
    refused = [(other_user.id, hired.expert.id), (test_user.id, template.id)]
    await experts_db.archive_expert(test_user.id, hired.expert.id)
    refused.append((test_user.id, hired.expert.id))
    for user_id, expert_id in refused:
        with pytest.raises(experts_db.ExpertNotFoundError):
            await experts_db.check_private_expert(user_id, expert_id)
        # A database manager from before check_private_expert is asked with
        # these two reads instead, and they refuse the same experts.
        assert (
            await experts_db.get_expert(user_id, expert_id, include_workflows=False)
            is None
        )
        with pytest.raises(experts_db.ExpertNotFoundError):
            await experts_db.resolve_private_expert_tenancy(user_id, expert_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_check_private_expert_skips_the_roster_only_reads():
    """The latest run and the weekly spend are roster card fields; a turn's
    check never needs them, and the latest-run read grows with the expert's
    history."""
    row = SimpleNamespace(
        id="expert-1", organizationId="personal-org", teamId="personal-team"
    )
    expert = SimpleNamespace(id="expert-1")
    manager = SimpleNamespace(find_first=AsyncMock(return_value=row))
    latest_runs = AsyncMock()
    weekly_spend = AsyncMock()
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=manager),
        patch.object(
            experts_db,
            "get_user_default_team",
            new=AsyncMock(return_value=("personal-org", "personal-team")),
        ),
        patch.object(
            experts_db, "has_live_resource_access", AsyncMock(return_value=True)
        ),
        patch.object(experts_db, "_latest_runs", latest_runs),
        patch.object(experts_db, "get_weekly_spend", weekly_spend),
        patch.object(experts_db, "to_model", return_value=expert) as to_model,
        patch.object(experts_db, "CheckedExpert", side_effect=SimpleNamespace),
    ):
        check = await experts_db.check_private_expert("owner-1", "expert-1")

    to_model.assert_called_once_with(row)
    assert check.expert is expert
    assert (check.organization_id, check.team_id) == ("personal-org", "personal-team")
    latest_runs.assert_not_awaited()
    weekly_spend.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_owner_can_update_expert_soul(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    updated = await experts_db.update_soul(
        test_user.id,
        hired.expert.id,
        ExpertSoulUpdate(
            name="Mara",
            identity="You are Mara, a thoughtful strategist.",
            voice_preferences="Warm, concise, and direct.",
            boundaries="Never invent customer evidence.",
        ),
    )

    assert updated.name == "Mara"
    assert updated.identity == "You are Mara, a thoughtful strategist."
    assert updated.voice_preferences == "Warm, concise, and direct."
    assert updated.boundaries == "Never invent customer evidence."


@pytest.mark.asyncio(loop_scope="session")
async def test_update_skills_attaches_library_skills_and_keeps_existing(
    server: SpinTestServer, test_user
):
    from backend.copilot.tools.skills import DEFAULT_SKILLS

    default_slug = DEFAULT_SKILLS[0].name
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await prisma.models.Expert.prisma().update(
        where={"id": hired.expert.id}, data={"skills": ["Marketplace Skill"]}
    )

    updated = await experts_db.update_skills(
        test_user.id, hired.expert.id, ["marketplace skill", default_slug.upper()]
    )

    assert updated.skills[0] == "Marketplace Skill"
    assert updated.skills[1].lower() == default_slug.lower()

    with pytest.raises(NotFoundError):
        await experts_db.update_skills(
            test_user.id, hired.expert.id, ["not-a-skill-anyone-has"]
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_update_skills_resolves_a_library_skill_by_its_listed_name(
    server: SpinTestServer, test_user, monkeypatch
):
    monkeypatch.setattr(experts_db, "find_user_skill_slugs", _slugs("deep-research"))
    monkeypatch.setattr(experts_db, "copy_skill_to_expert", _copied)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    updated = await experts_db.update_skills(
        test_user.id, hired.expert.id, ["deep research"]
    )

    assert updated.skills == ["deep-research"]


def _slugs(slug):
    async def _find(_user_id, names, organization_id=None):
        return {name.strip().lower(): slug for name in names}

    return _find


async def _copied(user_id, expert_id, name):
    return name


@pytest.mark.asyncio(loop_scope="session")
async def test_other_user_cannot_update_expert_soul(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.update_soul(
            other_user.id,
            hired.expert.id,
            ExpertSoulUpdate(
                name="Stolen",
                identity=hired.expert.identity,
                voice_preferences="",
                boundaries="",
            ),
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_templates_and_archived_experts_cannot_update_soul(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)
    soul = ExpertSoulUpdate(
        name="Mara",
        identity="You are Mara.",
        voice_preferences="Direct.",
        boundaries="Ask before sending.",
    )

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.update_soul(test_user.id, template.id, soul)
    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.update_soul(test_user.id, hired.expert.id, soul)


_CURRENT_SOUL = ExpertSoulUpdate(
    name="Mara",
    identity="You are Mara.",
    voice_preferences="Direct.",
    boundaries="Ask before sending.",
)
_NEXT_SOUL = ExpertSoulUpdate(
    name="Mara",
    identity="You are Mara, a thoughtful strategist.",
    voice_preferences="Direct.",
    boundaries="Ask before sending.",
)


async def _expert_with_known_soul(user_id: str) -> str:
    """Hire an expert and pin its soul to ``_CURRENT_SOUL``.

    The compare-and-set matches on the raw columns, so the expected values
    have to be ones this test wrote rather than whatever the template carried.
    """
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(user_id, template.id, None)
    await experts_db.update_soul(user_id, hired.expert.id, _CURRENT_SOUL)
    return hired.expert.id


async def _apply_next_soul(user_id: str, expert_id: str):
    return await experts_db.update_soul_if_current(
        user_id,
        expert_id,
        _NEXT_SOUL,
        expected_name=_CURRENT_SOUL.name,
        expected_identity=_CURRENT_SOUL.identity,
        expected_voice_preferences=_CURRENT_SOUL.voice_preferences,
        expected_boundaries=_CURRENT_SOUL.boundaries,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_if_current_refuses_a_soul_that_moved(
    server: SpinTestServer, test_user
):
    expert_id = await _expert_with_known_soul(test_user.id)
    await experts_db.update_soul(
        test_user.id,
        expert_id,
        _CURRENT_SOUL.model_copy(update={"identity": "Edited from the team UI."}),
    )

    assert await _apply_next_soul(test_user.id, expert_id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_if_current_reports_a_write_archived_mid_flight(
    server: SpinTestServer, test_user
):
    """The write commits, then the expert is archived before the read-back.

    ``get_expert`` hides archived rows by default, so a plain re-read would
    come back empty and the caller would report a landed edit as a refusal.
    """
    expert_id = await _expert_with_known_soul(test_user.id)
    real_get_expert = experts_db.get_expert

    async def archive_then_read(*args, **kwargs):
        await experts_db.archive_expert(test_user.id, expert_id)
        return await real_get_expert(*args, **kwargs)

    with patch.object(experts_db, "get_expert", side_effect=archive_then_read):
        updated = await _apply_next_soul(test_user.id, expert_id)

    assert updated is not None
    assert updated.identity == _NEXT_SOUL.identity
    assert updated.is_archived


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_if_current_raises_when_the_row_vanishes_after_the_write(
    server: SpinTestServer, test_user
):
    """A row that is gone outright must not share ``None`` with a refusal —
    the edit is committed, and the caller has to say so."""
    expert_id = await _expert_with_known_soul(test_user.id)

    with patch.object(experts_db, "get_expert", AsyncMock(return_value=None)):
        with pytest.raises(experts_db.ExpertWriteNotReadableError):
            await _apply_next_soul(test_user.id, expert_id)

    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    assert row is not None
    assert row.identity == _NEXT_SOUL.identity


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_copies_soul_fields_from_template(server: SpinTestServer, test_user):
    template = await _template(
        f"Otto {uuid.uuid4().hex[:8]}",
        identity="You are Otto, a playful writer.",
        voicePreferences="Direct, playful, and concise.",
        boundaries="Never publish without approval.",
    )

    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    assert hired.expert.identity == "You are Otto, a playful writer."
    assert hired.expert.voice_preferences == "Direct, playful, and concise."
    assert hired.expert.boundaries == "Never publish without approval."


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_from_template_with_samples_stores_plain_voice(
    server: SpinTestServer, test_user
):
    """A hire copies the plain description, never the template's sample
    envelope, so a skipped voice pick can't leave raw JSON in the prompt."""
    envelope = encode_voice_preferences(
        "Direct and concise.",
        [
            VoiceSample(label="Punchy", text="Ship it."),
            VoiceSample(label="Warm", text="Let's start with a story."),
        ],
    )
    template = await _template(
        f"Vox {uuid.uuid4().hex[:8]}",
        identity="You are Vox.",
        voicePreferences=envelope,
    )

    listed = next(t for t in await experts_db.list_templates() if t.id == template.id)
    assert len(listed.voice_samples) == 2
    assert listed.voice_preferences == "Direct and concise."

    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    assert hired.expert.voice_samples == []
    assert hired.expert.voice_preferences == "Direct and concise."
    assert "{" not in hired.expert.voice_preferences


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_roster_exposes_two_voice_samples_per_template(
    server: SpinTestServer, fixture_roster: dict[str, seed.RosterEntry]
):
    await _load_roster_store_assets()
    await seed.seed_roster(list(fixture_roster.values()))
    ids = await _seeded_template_ids_of(fixture_roster)
    # The seed writes drafts too, and list_templates hides them.
    seeded = {t.name: t for t in await experts_db.list_all_templates() if t.id in ids}
    for entry in fixture_roster.values():
        template = seeded[entry["name"]]
        assert len(template.voice_samples) == 2
        assert template.voice_preferences == entry["voice_preferences"]


@pytest.mark.asyncio(loop_scope="session")
async def test_remove_workflow_detaches_it_from_the_expert(
    server: SpinTestServer, test_user
):
    library_agent_id, _ = await _seed_own_library_agent(server, test_user.id)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.install_workflow(
        test_user.id, hired.expert.id, library_agent_id=library_agent_id
    )

    await experts_db.remove_workflow(test_user.id, hired.expert.id, installed.id)

    expert = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert expert is not None
    assert [w.id for w in expert.workflows] == []
    library_agent = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": library_agent_id}
    )
    assert library_agent is not None and not library_agent.isDeleted


@pytest.mark.asyncio(loop_scope="session")
async def test_a_workflow_whose_library_agent_was_deleted_is_not_offered(
    server: SpinTestServer, test_user
):
    library_agent_id, _ = await _seed_own_library_agent(server, test_user.id)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.install_workflow(
        test_user.id, hired.expert.id, library_agent_id=library_agent_id
    )
    # A cadence with no schedule is the "needs setup" state, which links too.
    await prisma.models.ExpertWorkflow.prisma().update(
        where={"id": installed.id}, data={"scheduleCron": "0 9 * * 1"}
    )
    assert await _setup_links(test_user.id, hired.expert.id) == {library_agent_id}

    await library_db.delete_library_agent(library_agent_id, test_user.id)

    with pytest.raises(NotFoundError):
        await library_db.get_library_agent(library_agent_id, test_user.id)
    expert = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert expert is not None
    assert [w.library_agent_id for w in expert.workflows] == []
    assert await _setup_links(test_user.id, hired.expert.id) == set()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_orphaned_workflow_row_with_null_source_is_not_offered(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    # Simulate an orphan row left with both source columns NULL (#17281)
    orphan = await prisma.models.ExpertWorkflow.prisma().create(
        data={"expertId": hired.expert.id}
    )
    try:
        expert = await experts_db.get_expert(test_user.id, hired.expert.id)
        assert expert is not None
        assert [w.id for w in expert.workflows] == []
        assert await _setup_links(test_user.id, hired.expert.id) == set()
    finally:
        await prisma.models.ExpertWorkflow.prisma().delete_many(where={"id": orphan.id})


@pytest.mark.asyncio(loop_scope="session")
async def test_soft_deleted_preload_listing_is_counted_in_failed_preloads_at_hire(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    await prisma.models.StoreListingVersion.prisma().update(
        where={"id": slv_id}, data={"isDeleted": True}
    )
    with patch.object(experts_db, "emit_funnel_event") as emit:
        result = await experts_db.hire_expert(test_user.id, template.id, None)
    emit.assert_called_once_with(
        test_user.id,
        "expert_hired",
        _expert_hired(result, template.id, failed_preloads_count=1),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_reinstalling_a_marketplace_workflow_restores_its_deleted_library_copy(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(
        name="Maria", preload_listings=[slv_id], preload_crons={slv_id: "0 9 * * 1"}
    )
    sched = AsyncMock()
    sched.add_execution_schedule = AsyncMock(return_value=SimpleNamespace(id="sched-1"))
    with patch.object(scheduling, "get_scheduler_client", return_value=sched):
        hired = await experts_db.hire_expert(test_user.id, template.id, None)
    first = hired.expert.workflows[0]
    assert first.library_agent_id is not None
    await library_db.delete_library_agent(first.library_agent_id, test_user.id)

    with patch.object(scheduling, "get_scheduler_client", return_value=sched):
        again = await experts_db.install_workflow(
            test_user.id, hired.expert.id, store_listing_version_id=slv_id
        )

    assert again.library_agent_id is not None
    await library_db.get_library_agent(again.library_agent_id, test_user.id)
    expert = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert expert is not None
    assert [w.id for w in expert.workflows] == [again.id]
    # The stale row's job is deleted with it, even if library cleanup missed it.
    sched.delete_schedule.assert_awaited_once_with("sched-1", user_id=test_user.id)
    rows = await prisma.models.ExpertWorkflow.prisma().find_many(
        where={"expertId": hired.expert.id}
    )
    assert [(r.id, r.scheduleId) for r in rows] == [(again.id, None)]


async def _setup_links(user_id: str, expert_id: str) -> set[str | None]:
    items = await expert_setup.list_setup_items(user_id)
    return {item.library_agent_id for item in items if item.expert_id == expert_id}


@pytest.mark.asyncio(loop_scope="session")
async def test_a_workflow_label_is_its_agents_name_for_the_owner_only(
    server: SpinTestServer, test_user
):
    library_agent_id, _ = await _seed_own_library_agent(server, test_user.id)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.install_workflow(
        test_user.id, hired.expert.id, library_agent_id=library_agent_id
    )

    label = await experts_db.get_workflow_label(test_user.id, installed.id)

    assert label is not None
    assert (label.expert_id, label.name) == (hired.expert.id, installed.name)
    assert label.name
    stranger = await _create_seed_user()
    assert await experts_db.get_workflow_label(stranger.id, installed.id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_remove_workflow_unknown_id_raises(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(NotFoundError):
        await experts_db.remove_workflow(test_user.id, hired.expert.id, "missing")


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_duplicate_returns_existing(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    a = await experts_db.install_workflow(
        test_user.id, hired.expert.id, store_listing_version_id=slv_id
    )
    b = await experts_db.install_workflow(
        test_user.id, hired.expert.id, store_listing_version_id=slv_id
    )
    assert a.id == b.id
    assert a.library_agent_id is not None
    assert a.store_listing_version_id == slv_id


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_returns_concurrent_winner(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    library_agent = await experts_db.library_db.add_store_agent_to_library(
        slv_id, test_user.id
    )
    winner = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": slv_id,
            "libraryAgentId": library_agent.id,
        },
        include={"LibraryAgent": True, "StoreListingVersion": True},
    )
    workflow_client = SimpleNamespace(
        find_first=AsyncMock(side_effect=[None, winner]),
        create=AsyncMock(side_effect=prisma.errors.UniqueViolationError({})),
    )

    with patch.object(
        prisma.models.ExpertWorkflow, "prisma", return_value=workflow_client
    ):
        installed = await experts_db.install_workflow(
            test_user.id, hired.expert.id, store_listing_version_id=slv_id
        )

    assert installed.id == winner.id
    assert workflow_client.find_first.await_count == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_reraises_race_without_winner(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    workflow_client = SimpleNamespace(
        find_first=AsyncMock(side_effect=[None, None]),
        create=AsyncMock(side_effect=prisma.errors.UniqueViolationError({})),
    )

    with (
        patch.object(
            prisma.models.ExpertWorkflow, "prisma", return_value=workflow_client
        ),
        pytest.raises(prisma.errors.UniqueViolationError),
    ):
        await experts_db.install_workflow(
            test_user.id, hired.expert.id, store_listing_version_id=slv_id
        )

    assert workflow_client.find_first.await_count == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_reuses_library_agent_without_resetting_settings(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    library_agent = await experts_db.library_db.add_store_agent_to_library(
        slv_id, test_user.id
    )
    expected_settings = GraphSettings(
        human_in_the_loop_safe_mode=False,
        builder_chat_session_id="builder-session",
    )
    await prisma.models.LibraryAgent.prisma().update(
        where={"id": library_agent.id},
        data={"settings": SafeJson(expected_settings.model_dump())},
    )
    before_count = await prisma.models.LibraryAgent.prisma().count(
        where={"userId": test_user.id}
    )

    installed = await experts_db.install_workflow(
        test_user.id, hired.expert.id, store_listing_version_id=slv_id
    )

    persisted = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": library_agent.id}
    )
    after_count = await prisma.models.LibraryAgent.prisma().count(
        where={"userId": test_user.id}
    )
    assert persisted is not None
    assert installed.library_agent_id == library_agent.id
    assert after_count == before_count
    assert GraphSettings.model_validate(persisted.settings) == expected_settings


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_restores_archived_deleted_library_agent(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    library_agent = await experts_db.library_db.add_store_agent_to_library(
        slv_id, test_user.id
    )
    expected_settings = GraphSettings(
        human_in_the_loop_safe_mode=False,
        builder_chat_session_id="restored-builder-session",
    )
    await prisma.models.LibraryAgent.prisma().update(
        where={"id": library_agent.id},
        data={
            "isArchived": True,
            "isDeleted": True,
            "settings": SafeJson(expected_settings.model_dump()),
        },
    )

    installed = await experts_db.install_workflow(
        test_user.id, hired.expert.id, store_listing_version_id=slv_id
    )

    restored = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": library_agent.id}
    )
    assert restored is not None
    assert installed.library_agent_id == library_agent.id
    assert not restored.isArchived
    assert not restored.isDeleted
    assert GraphSettings.model_validate(restored.settings) == expected_settings


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_rejects_unapproved_store_version(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    await prisma.models.StoreListingVersion.prisma().update(
        where={"id": slv_id},
        data={"submissionStatus": prisma.enums.SubmissionStatus.DRAFT},
    )
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(NotFoundError):
        await experts_db.install_workflow(
            test_user.id, hired.expert.id, store_listing_version_id=slv_id
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_from_own_library_agent(
    server: SpinTestServer, test_user
):
    """The unpublished-agent case: no listing version, and the row still
    carries the agent's own name so the UI is not left with a placeholder."""
    library_agent_id, agent_name = await _seed_own_library_agent(server, test_user.id)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    installed = await experts_db.install_workflow(
        test_user.id, hired.expert.id, library_agent_id=library_agent_id
    )

    assert installed.library_agent_id == library_agent_id
    assert installed.store_listing_version_id is None
    assert installed.name == agent_name
    assert installed.graph_id is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_from_library_agent_is_idempotent(
    server: SpinTestServer, test_user
):
    library_agent_id, _ = await _seed_own_library_agent(server, test_user.id)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    a = await experts_db.install_workflow(
        test_user.id, hired.expert.id, library_agent_id=library_agent_id
    )
    b = await experts_db.install_workflow(
        test_user.id, hired.expert.id, library_agent_id=library_agent_id
    )

    assert a.id == b.id
    assert (
        await prisma.models.ExpertWorkflow.prisma().count(
            where={"expertId": hired.expert.id, "libraryAgentId": library_agent_id}
        )
        == 1
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_rejects_other_users_library_agent(
    server: SpinTestServer, test_user, other_user
):
    library_agent_id, _ = await _seed_own_library_agent(server, other_user.id)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(NotFoundError):
        await experts_db.install_workflow(
            test_user.id, hired.expert.id, library_agent_id=library_agent_id
        )

    assert (
        await prisma.models.ExpertWorkflow.prisma().count(
            where={"expertId": hired.expert.id}
        )
        == 0
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_rejects_deleted_library_agent(
    server: SpinTestServer, test_user
):
    library_agent_id, _ = await _seed_own_library_agent(server, test_user.id)
    await prisma.models.LibraryAgent.prisma().update(
        where={"id": library_agent_id}, data={"isDeleted": True}
    )
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(NotFoundError):
        await experts_db.install_workflow(
            test_user.id, hired.expert.id, library_agent_id=library_agent_id
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_library_path_dedupes_marketplace_row(
    server: SpinTestServer, test_user
):
    """Installing a listing and then its resulting library agent is one
    attachment, not two — the marketplace install already set libraryAgentId."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    from_listing = await experts_db.install_workflow(
        test_user.id, hired.expert.id, store_listing_version_id=slv_id
    )
    assert from_listing.library_agent_id is not None
    from_library = await experts_db.install_workflow(
        test_user.id, hired.expert.id, library_agent_id=from_listing.library_agent_id
    )

    assert from_library.id == from_listing.id
    assert from_library.store_listing_version_id == slv_id


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_requires_exactly_one_source(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(ValueError):
        await experts_db.install_workflow(test_user.id, hired.expert.id)
    with pytest.raises(ValueError):
        await experts_db.install_workflow(
            test_user.id,
            hired.expert.id,
            store_listing_version_id="slv-1",
            library_agent_id="library-agent-1",
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_resolve_expert_for_graph_unique_match(
    server: SpinTestServer, test_user, other_user
):
    """Manually scheduling an expert-installed workflow must keep the
    attribution: a unique (user, graph) → expert match resolves."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    graph_id = hired.expert.workflows[0].graph_id
    assert graph_id is not None

    resolved = await experts_db.resolve_expert_for_graph(test_user.id, graph_id)
    assert resolved == hired.expert.id
    assert await experts_db.resolve_expert_for_graph(other_user.id, graph_id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_resolve_expert_for_graph_ambiguous_returns_none(
    server: SpinTestServer, test_user
):
    """Two experts sharing one installed workflow (same LibraryAgent) make
    the join ambiguous — resolution must decline rather than guess."""
    slv_id = await _seed_store_listing(server)
    template_a = await _seed_template(name="Maria", preload_listings=[slv_id])
    template_b = await _seed_template(name="Max", preload_listings=[slv_id])
    hired_a = await experts_db.hire_expert(test_user.id, template_a.id, None)
    await experts_db.hire_expert(test_user.id, template_b.id, None)
    graph_id = hired_a.expert.workflows[0].graph_id
    assert graph_id is not None

    assert await experts_db.resolve_expert_for_graph(test_user.id, graph_id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_resolve_expert_for_graph_fails_closed_on_non_private_expert(
    server: SpinTestServer, test_user
):
    """A graph mapped to a TEAM/ORG expert must error (mirroring the 404 the
    explicit-id path gives) instead of silently detaching attribution — an
    unattributed run would bypass the expert budget guard entirely."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    graph_id = hired.expert.workflows[0].graph_id
    assert graph_id is not None
    await prisma.models.Expert.prisma().update(
        where={"id": hired.expert.id},
        data={"visibility": prisma.enums.ResourceVisibility.ORG},
    )

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.resolve_expert_for_graph(test_user.id, graph_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_expert_row_exists_is_lenient_about_archive_state(
    server: SpinTestServer, test_user, other_user
):
    """The scheduler's recovery check must see archived rows (so schedules
    survive) but not other users' rows or vanished ids."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)

    assert await experts_db.expert_row_exists(test_user.id, hired.expert.id) is True
    assert await experts_db.expert_row_exists(other_user.id, hired.expert.id) is False
    assert await experts_db.expert_row_exists(test_user.id, "no-such-expert") is False


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_creates_schedule_from_template_cadence(
    server: SpinTestServer, test_user
):
    """A roster preload with a cadence gets its schedule created at hire
    time, attributed to the expert, with the schedule id recorded."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(
        name="Frankie",
        preload_listings=[slv_id],
        preload_crons={slv_id: "40 7 * * *"},
    )
    mock_scheduler = AsyncMock()
    mock_scheduler.add_execution_schedule = AsyncMock(
        return_value=SimpleNamespace(id="sched-1")
    )
    with patch.object(scheduling, "get_scheduler_client", return_value=mock_scheduler):
        result = await experts_db.hire_expert(test_user.id, template.id, None)

    wf = result.expert.workflows[0]
    assert wf.schedule_cron == "40 7 * * *"
    assert wf.schedule_id == "sched-1"
    assert result.expert.setup_status == "ready"
    call_kwargs = mock_scheduler.add_execution_schedule.call_args.kwargs
    assert call_kwargs["cron"] == "40 7 * * *"
    assert call_kwargs["expert_id"] == result.expert.id


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_creates_the_schedule_on_the_hiring_users_clock(
    server: SpinTestServer, test_user
):
    """A 07:40 cadence means 07:40 where the user is, not UTC."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(
        name="Frankie",
        preload_listings=[slv_id],
        preload_crons={slv_id: "40 7 * * *"},
    )
    mock_scheduler = AsyncMock()
    mock_scheduler.add_execution_schedule = AsyncMock(
        return_value=SimpleNamespace(id="sched-tz")
    )
    with (
        patch.object(scheduling, "get_scheduler_client", return_value=mock_scheduler),
        patch.object(
            experts_db,
            "get_user_by_id",
            new=AsyncMock(return_value=SimpleNamespace(timezone="Pacific/Auckland")),
        ),
    ):
        await experts_db.hire_expert(test_user.id, template.id, None)

    kwargs = mock_scheduler.add_execution_schedule.call_args.kwargs
    assert kwargs["user_timezone"] == "Pacific/Auckland"


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_skips_the_schedule_when_the_graph_needs_user_input(
    server: SpinTestServer, test_user
):
    """A cadence on a workflow whose inputs only the user can supply gets no
    schedule: the cadence stays on the row so the Team page can ask for them."""
    slv_id = await _seed_store_listing(server, input_value=None)
    template = await _seed_template(
        name="Frankie",
        preload_listings=[slv_id],
        preload_crons={slv_id: "40 7 * * *"},
    )
    mock_scheduler = AsyncMock()
    mock_scheduler.add_execution_schedule = AsyncMock(
        return_value=SimpleNamespace(id="sched-1")
    )
    with patch.object(scheduling, "get_scheduler_client", return_value=mock_scheduler):
        result = await experts_db.hire_expert(test_user.id, template.id, None)

    wf = result.expert.workflows[0]
    assert wf.schedule_cron == "40 7 * * *"
    assert wf.schedule_id is None
    assert result.expert.setup_status == "ready"
    mock_scheduler.add_execution_schedule.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_setup_asks_for_the_inputs_a_hired_marketplace_workflow_needs(
    server: SpinTestServer, test_user
):
    """...and the Team page's Setup needed asks for them. It reads the
    workflow's graph in the expert's organization, where the hire installed
    it: read outside it, the marketplace graph isn't found, and the row hands
    over the bare workflow instead of the inputs it needs."""
    slv_id = await _seed_store_listing(server, input_value=None)
    template = await _seed_template(
        name="Frankie",
        preload_listings=[slv_id],
        preload_crons={slv_id: "40 7 * * *"},
    )
    with patch.object(scheduling, "get_scheduler_client", return_value=AsyncMock()):
        hired = await experts_db.hire_expert(test_user.id, template.id, None)
    [workflow] = hired.expert.workflows

    items = [
        item
        for item in await expert_setup.list_setup_items(test_user.id)
        if item.expert_id == hired.expert.id
    ]

    assert [(item.workflow_id, item.resolution) for item in items] == [
        (workflow.id, "inputs")
    ]
    assert items[0].missing_inputs


@pytest.mark.asyncio(loop_scope="session")
async def test_the_scheduler_accepts_a_schedule_missing_a_required_input(
    server: SpinTestServer, test_user
):
    """Why the skip above is load-bearing: nothing downstream refuses it.

    ``add_graph_execution_schedule`` validates through this call, and an
    ``AgentInputBlock`` with no value validates clean — so an unguarded
    install creates a schedule that fires daily on an input yielding nothing.
    """
    slv_id = await _seed_store_listing(server, input_value=None)
    template = await _seed_template(name="Frankie", preload_listings=[slv_id])
    result = await experts_db.hire_expert(test_user.id, template.id, None)
    library_agent_id = result.expert.workflows[0].library_agent_id
    assert library_agent_id is not None
    library_agent = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": library_agent_id}
    )
    assert library_agent is not None

    await execution_utils.validate_and_construct_node_execution_input(
        graph_id=library_agent.agentGraphId,
        user_id=test_user.id,
        graph_inputs={},
        graph_version=library_agent.agentGraphVersion,
        # Where the hire installed it, as the scheduler reads it.
        organization_id=library_agent.organizationId,
        team_id_restriction=library_agent.teamId,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_schedule_failure_marks_needs_setup(
    server: SpinTestServer, test_user
):
    """Schedule creation failing (e.g. missing credentials) must not sink
    the hire or the install: the cadence is kept, schedule_id stays None."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(
        name="Frankie",
        preload_listings=[slv_id],
        preload_crons={slv_id: "40 7 * * *"},
    )
    mock_scheduler = AsyncMock()
    mock_scheduler.add_execution_schedule = AsyncMock(
        side_effect=RuntimeError("graph validation failed")
    )
    with patch.object(scheduling, "get_scheduler_client", return_value=mock_scheduler):
        result = await experts_db.hire_expert(test_user.id, template.id, None)

    wf = result.expert.workflows[0]
    assert wf.library_agent_id is not None
    assert wf.schedule_cron == "40 7 * * *"
    assert wf.schedule_id is None
    assert result.expert.setup_status == "ready"


@pytest.mark.asyncio(loop_scope="session")
async def test_attributed_writes_fail_closed_when_archived_after_validation(
    server: SpinTestServer,
):
    """An archive between an earlier lookup and either durable write wins.

    Both ChatSession and AgentPreset creation refuse the stale expert id
    (fail closed) rather than silently persisting detached/attributed work —
    the caller gets a not-found it can surface, not a session or preset in an
    unexpected memory scope.
    """
    slv_id = await _seed_store_listing(server)
    owner = await _create_seed_user()
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    hired = await experts_db.hire_expert(owner.id, template.id, None)
    expert_id = hired.expert.id
    workflow = hired.expert.workflows[0]
    assert workflow.library_agent_id is not None
    library_agent = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": workflow.library_agent_id}
    )
    assert library_agent is not None

    assert (
        await experts_db.resolve_attributable_expert(owner.id, expert_id) == expert_id
    )
    await prisma.models.Expert.prisma().update(
        where={"id": expert_id}, data={"isArchived": True}
    )

    with pytest.raises(experts_db.ExpertNotFoundError):
        await create_chat_session(
            owner.id,
            dry_run=False,
            expert_id=expert_id,
        )

    with pytest.raises(NotFoundError):
        await library_db.create_preset(
            owner.id,
            library_model.LibraryAgentPresetCreatable(
                graph_id=library_agent.agentGraphId,
                graph_version=library_agent.agentGraphVersion,
                inputs={},
                credentials={},
                name="Atomic attribution fallback",
                description="",
            ),
            expert_id=expert_id,
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_archive_pauses_detaches_and_revive_reattaches(
    server: SpinTestServer, test_user
):
    """Archiving must leave no orphaned firing: presets deactivate, schedules
    pause, and the pause is logged. Re-hiring reverses all of it."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(
        name="Frankie",
        preload_listings=[slv_id],
        preload_crons={slv_id: "40 7 * * *"},
    )
    sched = AsyncMock()
    sched.add_execution_schedule = AsyncMock(return_value=SimpleNamespace(id="sched-1"))
    sched.pause_schedule = AsyncMock()
    sched.resume_schedule = AsyncMock()

    with patch.object(scheduling, "get_scheduler_client", return_value=sched):
        hired = await experts_db.hire_expert(test_user.id, template.id, None)
        expert_id = hired.expert.id
        wf = hired.expert.workflows[0]
        assert wf.library_agent_id is not None
        library_agent = await prisma.models.LibraryAgent.prisma().find_unique(
            where={"id": wf.library_agent_id}
        )
        assert library_agent is not None
        await join_test_org(test_user.id)
        preset = await prisma.models.AgentPreset.prisma().create(
            data={
                "organizationId": "org-test",
                "userId": test_user.id,
                "name": "Email trigger",
                "description": "",
                "agentGraphId": library_agent.agentGraphId,
                "agentGraphVersion": library_agent.agentGraphVersion,
                "expertId": expert_id,
            }
        )
        disabled_preset = await prisma.models.AgentPreset.prisma().create(
            data={
                "organizationId": "org-test",
                "userId": test_user.id,
                "name": "Manually disabled trigger",
                "description": "",
                "agentGraphId": library_agent.agentGraphId,
                "agentGraphVersion": library_agent.agentGraphVersion,
                "expertId": expert_id,
                "isActive": False,
            }
        )
        sched.get_execution_schedules = AsyncMock(
            return_value=[
                SimpleNamespace(
                    kind="graph", id="sched-1", name="n", expert_id=expert_id
                )
            ]
        )
        await experts_db.archive_expert(test_user.id, expert_id)

    # Keyword args matter: passed positionally, user_id binds to graph_id
    # and the filter silently matches nothing.
    sched.get_execution_schedules.assert_awaited_with(
        user_id=test_user.id, kind="graph", include_paused=False
    )
    preset_row = await prisma.models.AgentPreset.prisma().find_unique(
        where={"id": preset.id}
    )
    assert preset_row is not None and preset_row.isActive is False
    assert preset_row.deactivatedByExpertArchive is True
    disabled_row = await prisma.models.AgentPreset.prisma().find_unique(
        where={"id": disabled_preset.id}
    )
    assert disabled_row is not None and disabled_row.isActive is False
    assert disabled_row.deactivatedByExpertArchive is False
    expert_row = await prisma.models.Expert.prisma().find_unique(
        where={"id": expert_id}
    )
    assert expert_row is not None and expert_row.schedulesPausedAt is not None
    events = await prisma.models.ExpertPauseEvent.prisma().find_many(
        where={"expertId": expert_id}
    )
    assert any(e.clearedAt is None for e in events)
    sched.pause_schedule.assert_awaited_once_with(
        "sched-1", user_id=test_user.id, for_expert_archive=True
    )
    # Paused, not deleted: the pointer survives so the same job is resumed
    # rather than a second one being created alongside it.
    wf_row = await prisma.models.ExpertWorkflow.prisma().find_first(
        where={"expertId": expert_id}
    )
    assert wf_row is not None and wf_row.scheduleId == "sched-1"

    with patch.object(scheduling, "get_scheduler_client", return_value=sched):
        revived = await experts_db.hire_expert(test_user.id, template.id, None)

    # Only a schedule the archive paused comes back; the scheduler checks.
    sched.resume_schedule.assert_awaited_once_with(
        "sched-1", user_id=test_user.id, only_if_paused_by_expert_archive=True
    )
    # Resume has to look through the paused jobs; the default read hides them.
    sched.get_execution_schedules.assert_awaited_with(
        user_id=test_user.id, kind="graph", include_paused=True
    )
    sched.add_execution_schedule.assert_awaited_once()
    assert revived.expert.schedules_paused_at is None
    preset_row = await prisma.models.AgentPreset.prisma().find_unique(
        where={"id": preset.id}
    )
    assert preset_row is not None and preset_row.isActive is True
    assert preset_row.deactivatedByExpertArchive is False
    # The preset the user disabled before archiving must not come back on.
    disabled_row = await prisma.models.AgentPreset.prisma().find_unique(
        where={"id": disabled_preset.id}
    )
    assert disabled_row is not None and disabled_row.isActive is False
    wf_row = await prisma.models.ExpertWorkflow.prisma().find_first(
        where={"expertId": expert_id}
    )
    assert wf_row is not None and wf_row.scheduleId == "sched-1"


@pytest.mark.asyncio(loop_scope="session")
async def test_detach_survives_a_schedule_that_cannot_pause(
    server: SpinTestServer, test_user
):
    """A schedule the scheduler refuses to pause must not abort the archive:
    the remaining schedules still pause and the run-time gate stops the
    survivor from actually executing."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(
        name="Frankie",
        preload_listings=[slv_id],
        preload_crons={slv_id: "40 7 * * *"},
    )
    sched = AsyncMock()
    sched.add_execution_schedule = AsyncMock(return_value=SimpleNamespace(id="sched-1"))
    sched.pause_schedule = AsyncMock(side_effect=[RuntimeError("scheduler down"), None])

    with patch.object(scheduling, "get_scheduler_client", return_value=sched):
        hired = await experts_db.hire_expert(test_user.id, template.id, None)
        expert_id = hired.expert.id
        sched.get_execution_schedules = AsyncMock(
            return_value=[
                SimpleNamespace(
                    kind="graph", id="sched-stuck", name="n", expert_id=expert_id
                ),
                SimpleNamespace(
                    kind="graph", id="sched-1", name="n", expert_id=expert_id
                ),
            ]
        )
        await scheduling.detach_expert_triggers(test_user.id, expert_id)

    assert [c.args[0] for c in sched.pause_schedule.await_args_list] == [
        "sched-stuck",
        "sched-1",
    ]
    wf_row = await prisma.models.ExpertWorkflow.prisma().find_first(
        where={"expertId": expert_id}
    )
    assert wf_row is not None and wf_row.scheduleId == "sched-1"


@pytest.mark.asyncio(loop_scope="session")
async def test_user_created_schedule_survives_fire_and_rehire(
    server: SpinTestServer, test_user
):
    """The schedule a user set up themselves has no ExpertWorkflow cadence
    backing it, so it is unrecoverable if archiving deletes it. Firing must
    pause it by expert attribution alone and re-hiring must bring back that
    same job — inputs and all — not a reconstruction."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Frankie", preload_listings=[slv_id])
    sched = AsyncMock()
    sched.pause_schedule = AsyncMock()
    sched.resume_schedule = AsyncMock()

    with patch.object(scheduling, "get_scheduler_client", return_value=sched):
        hired = await experts_db.hire_expert(test_user.id, template.id, None)
        expert_id = hired.expert.id
        # No preload cron, so nothing was scheduled at hire time and no
        # ExpertWorkflow row carries a cadence to rebuild from.
        sched.add_execution_schedule.assert_not_awaited()
        wf_row = await prisma.models.ExpertWorkflow.prisma().find_first(
            where={"expertId": expert_id}
        )
        assert wf_row is not None and wf_row.scheduleCron is None

        # The user then creates their own schedule through the scheduling
        # UI or chat; it carries expert attribution but nothing else.
        user_schedule = SimpleNamespace(
            kind="graph", id="user-sched", name="Weekly report", expert_id=expert_id
        )
        sched.get_execution_schedules = AsyncMock(return_value=[user_schedule])

        await experts_db.archive_expert(test_user.id, expert_id)
        revived = await experts_db.hire_expert(test_user.id, template.id, None)

    sched.pause_schedule.assert_awaited_once_with(
        "user-sched", user_id=test_user.id, for_expert_archive=True
    )
    sched.resume_schedule.assert_awaited_once_with(
        "user-sched", user_id=test_user.id, only_if_paused_by_expert_archive=True
    )
    # Restored by resuming the original job, never by creating a new one.
    sched.add_execution_schedule.assert_not_awaited()
    assert revived.expert.is_archived is False
    assert revived.expert.schedules_paused_at is None


@pytest.mark.asyncio(loop_scope="session")
async def test_enforce_budget_pauses_blocks_and_resumes(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Max", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await prisma.models.Expert.prisma().update(
        where={"id": hired.expert.id}, data={"weeklyBudget": 100}
    )

    with (
        patch.object(scheduling, "get_weekly_spend", new=AsyncMock(return_value=150)),
        pytest.raises(ExpertRunPausedError),
    ):
        await scheduling.enforce_expert_run_budget(test_user.id, hired.expert.id)

    row = await prisma.models.Expert.prisma().find_unique(where={"id": hired.expert.id})
    assert row is not None and row.schedulesPausedAt is not None

    with pytest.raises(ExpertRunPausedError):
        await scheduling.enforce_expert_run_budget(test_user.id, hired.expert.id)

    # Resume must forgive the week's tracked spend, or the still-breached
    # counter re-pauses her on the very next fire and Resume is a no-op
    # until the ISO week rolls over.
    with patch.object(scheduling, "reset_weekly_spend", new=AsyncMock()) as reset_spend:
        assert await scheduling.resume_expert_schedules(test_user.id, hired.expert.id)
    reset_spend.assert_awaited_once_with(hired.expert.id)
    events = await prisma.models.ExpertPauseEvent.prisma().find_many(
        where={"expertId": hired.expert.id}
    )
    assert events and all(e.clearedAt is not None for e in events)
    with patch.object(scheduling, "get_weekly_spend", new=AsyncMock(return_value=10)):
        await scheduling.enforce_expert_run_budget(test_user.id, hired.expert.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_roster_round_trip(
    server: SpinTestServer, fixture_roster: dict[str, seed.RosterEntry]
):
    await _load_roster_store_assets()
    roster = list(fixture_roster.values())
    first = await seed.seed_roster(roster)
    assert first == {
        "created": [entry["key"] for entry in roster],
        "updated": [],
        "retired": [],
    }
    first_ids = await _seeded_template_ids_of(fixture_roster)
    assert len(first_ids) == len(fixture_roster)

    # The seed writes drafts too, and list_templates hides them.
    templates = await experts_db.list_all_templates()
    seeded = {t.name: t for t in templates if t.id in first_ids}
    assert {e["name"] for e in fixture_roster.values()} == set(seeded)
    for entry in fixture_roster.values():
        template = seeded[entry["name"]]
        assert template.is_template
        assert template.role == entry["role"]
        assert template.job_title == entry["job_title"]
        assert template.identity == entry["identity"]

    second = await seed.seed_roster(roster)
    assert second["created"] == []
    assert second["updated"] == [entry["key"] for entry in roster]
    second_ids = await _seeded_template_ids_of(fixture_roster)
    assert first_ids == second_ids

    templates_after = await experts_db.list_all_templates()
    seeded_after = [t for t in templates_after if t.id in second_ids]
    assert len(seeded_after) == len(fixture_roster)


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_roster_archives_a_retired_template(
    server: SpinTestServer,
    fixture_roster: dict[str, seed.RosterEntry],
    monkeypatch: pytest.MonkeyPatch,
):
    """A template folded into another entry keeps its row — hires point at it
    through sourceTemplateId — so the seed archives it off the Team page
    instead of deleting it, and leaves every live template alone."""
    await _load_roster_store_assets()
    retired = await _seed_template(name="Retired", preload_listings=[])
    retired_key = f"retired-{uuid.uuid4().hex[:8]}"
    await prisma.models.Expert.prisma().update(
        where={"id": retired.id}, data={"templateKey": retired_key}
    )
    legacy = await _seed_template(name="Legacy", preload_listings=[])
    # A template seeded before keys existed is still retired by its name.
    monkeypatch.setattr(seed, "RETIRED_TEMPLATES", [legacy.name])

    summary = await seed.seed_roster(
        list(fixture_roster.values()), retired_keys=[retired_key]
    )
    ids = await _seeded_template_ids_of(fixture_roster)

    assert summary["retired"] == sorted([retired_key, legacy.name])
    for archived in (retired, legacy):
        row = await prisma.models.Expert.prisma().find_unique(where={"id": archived.id})
        assert row is not None and row.isArchived
    # The seed writes drafts too, and list_templates hides them.
    listed = {t.id for t in await experts_db.list_all_templates()}
    assert retired.id not in listed
    assert legacy.id not in listed
    assert set(ids) <= listed


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_roster_rejects_missing_preloads_before_template_mutation(
    monkeypatch: pytest.MonkeyPatch, real_roster: list[seed.RosterEntry]
):
    resolve = AsyncMock(return_value=None)
    upsert = AsyncMock()
    monkeypatch.setattr(seed, "_resolve_active_version_id", resolve)
    monkeypatch.setattr(seed, "_upsert_template", upsert)

    with pytest.raises(RuntimeError, match="Load marketplace store assets"):
        await seed.seed_roster(real_roster)

    assert resolve.await_count == len(_roster_preload_slugs(real_roster))
    upsert.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_roster_preload_counts_and_scheduled_cadences(
    real_roster: list[seed.RosterEntry],
):
    """Launch invariant, checked without a DB: a persona ships either no
    workflows or two to four, every preload is a listing the checked-in store
    assets carry, and a cadence goes only on a workflow that is safe to run
    unattended, so a cron added to one that acts outside the platform fails
    here rather than firing on someone's account."""
    metadata = await store_assets.load_csv_metadata()
    available = {meta["slug"] for meta in metadata.values() if meta["is_available"]}
    for entry in real_roster:
        name, preloads = entry["name"], entry["preloads"]
        assert preloads == [] or 2 <= len(preloads) <= 4, name
        for preload in preloads:
            assert entry.get("is_draft") or preload["slug"] in available, (
                name,
                preload["slug"],
            )
            if preload["cron"] is not None:
                reviewed = UNATTENDED_SAFE_PRELOADS.get(preload["slug"], set())
                assert preload["cron"] in reviewed, (name, preload)


def _catalog_package_slugs(root: Path) -> set[str]:
    """Slugs the catalog lists in catalog.yml and ships a SKILL.md for."""
    return {
        entry["slug"]
        for entry in load_catalog(root)
        if (root / "skills" / entry["slug"] / "SKILL.md").is_file()
    }


def test_roster_bundled_skills_are_catalog_packages(
    catalog_root: Path, real_roster: list[seed.RosterEntry]
):
    """Every bundled slug must be a package in the same catalog, or publishing
    it leaves seed_roster raising at _resolve_roster_skills against a real
    database. (load_release enforces this too, once release.json is built.)"""
    available = _catalog_package_slugs(catalog_root)
    for entry in real_roster:
        for slug in entry["bundled_skills"]:
            assert slug in available, (entry["name"], slug)


def test_roster_bundled_skills_are_hub_slugs(real_roster: list[seed.RosterEntry]):
    for entry in real_roster:
        for slug in entry["bundled_skills"]:
            assert _NAME_RE.match(slug), (entry["name"], slug)


def test_operations_experts_bundle_skills_and_no_preloads(
    roster_by_name: dict[str, seed.RosterEntry],
):
    for name in OPERATIONS_EXPERTS:
        assert roster_by_name[name]["bundled_skills"]
        assert roster_by_name[name]["preloads"] == []


def test_skills_only_roster_bundles_skills_and_no_preloads(
    roster_by_name: dict[str, seed.RosterEntry],
):
    for name in SKILLS_ONLY_ROSTER:
        entry = roster_by_name[name]
        assert entry["bundled_skills"]
        assert entry["preloads"] == []


def test_wave_three_experts_are_skills_only_with_ordered_packs(
    roster_by_name: dict[str, seed.RosterEntry],
):
    for name in EXPECTED_WAVE_THREE:
        entry = roster_by_name[name]
        assert entry["bundled_skills"]
        assert entry["preloads"] == []
        assert entry["routines"] == []
        assert entry["day_one"], name
        assert all(item.timing for item in entry["day_one"]), name
        assert len(entry["voice_samples"]) == 2


def test_wave_three_covers_exactly_the_nine_new_experts():
    assert set(EXPECTED_WAVE_THREE) == {
        "Sasha",
        "Priya",
        "Marco",
        "Noor",
        "Casey",
        "Ines",
        "Omar",
        "Lena",
        "Kai",
    }


def test_the_roster_carries_the_named_experts_with_unique_names(
    real_roster: list[seed.RosterEntry],
):
    """The experts these tests name are on the roster, however many others the
    catalog adds. Names must be unique: two entries sharing one is what forced
    the rename of this branch's Casey, Priya and Sasha when dev's wave three
    landed."""
    names = [entry["name"] for entry in real_roster]
    assert len(names) == len(set(names))
    named = {
        *SKILLS_ONLY_ROSTER,
        *OPERATIONS_EXPERTS,
        *FINANCE_AND_ANALYTICS_EXPERTS,
        *EXPECTED_WAVE_THREE,
    }
    assert named <= set(names), named - set(names)


def test_retired_templates_are_off_the_roster(real_roster: list[seed.RosterEntry]):
    """A name in both lists would be archived and re-upserted on every run."""
    names = {entry["name"] for entry in real_roster}
    assert not names & set(seed.RETIRED_TEMPLATES), names & set(seed.RETIRED_TEMPLATES)


def test_wave_three_experts_do_not_share_skills(
    roster_by_name: dict[str, seed.RosterEntry],
):
    # Each wave-three expert owns its pack; the catalog check covers that
    # every slug is a package (test_roster_bundled_skills_are_catalog_packages).
    for name in EXPECTED_WAVE_THREE:
        skills = roster_by_name[name]["bundled_skills"]
        assert len(skills) == len(set(skills))


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_resolves_bundled_skill_slugs_to_listing_ids(
    server: SpinTestServer, hub_listing
):
    roster = [_roster_entry(bundled_skills=[hub_listing.slug])]
    template = await _seed_template(name="Maria", preload_listings=[])

    resolved = await seed._resolve_roster_skills(roster)
    await seed._sync_bundled_skills(template.id, [resolved[hub_listing.slug]])
    rows = await prisma.models.ExpertSkillListing.prisma().find_many(
        where={"expertId": template.id}
    )
    assert [row.skillListingId for row in rows] == [hub_listing.id]

    await seed._sync_bundled_skills(template.id, [])
    remaining = await prisma.models.ExpertSkillListing.prisma().count(
        where={"expertId": template.id}
    )
    assert remaining == 0


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_roster_rejects_unknown_bundled_skills_before_template_mutation(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(seed, "_resolve_roster_preloads", AsyncMock(return_value={}))
    upsert = AsyncMock()
    monkeypatch.setattr(seed, "_upsert_template", upsert)

    with pytest.raises(RuntimeError, match="no-such-hub-skill"):
        await seed.seed_roster([_roster_entry(bundled_skills=["no-such-hub-skill"])])

    upsert.assert_not_awaited()


def test_roster_day_one_promises_match_work_the_expert_can_do_on_request(
    real_roster: list[seed.RosterEntry],
):
    """Day-one copy may describe draft work, but not an unattended cadence.

    The cards themselves are catalog content: pinning their titles and timings
    here broke this suite on every catalog soul edit, so this checks that no
    card's title or timing puts a clock on the work. Descriptions are left
    alone, since advice can name a cadence ("what to set aside each month").
    """
    day_one = {entry["name"]: entry["day_one"] for entry in real_roster}

    for name, items in day_one.items():
        assert len(items) <= EXPERT_DAY_ONE_MAX_ITEMS, name
        for item in items:
            assert item.title and item.timing, (name, item.title)
            for copy in (item.title, item.timing):
                assert not _CLOCK_COPY.search(copy), (name, copy)


@pytest.mark.parametrize(
    "copy",
    [
        "weekly",
        "Every Monday",
        "Fridays",
        "9am",
        "8:30 pm",
        "at 09:00",
        "17:45",
        "once a week",
        "twice a week",
        "twice per week",
        "three times per month",
        "every two weeks",
        "biweekly",
        "weekdays",
        "each business day",
        "every hour",
        "every quarter",
        "annually",
    ],
)
def test_clock_copy_catches_cadences_and_times_of_day(copy: str):
    assert _CLOCK_COPY.search(copy)


@pytest.mark.parametrize(
    "copy",
    [
        "day 1",
        "week 1",
        "on request",
        "after CRM export",
        "once your numbers are connected",
        "with every ad",
        "Your week, protected",
        "Pricing from £3.50",
        "once a deal closes",
    ],
)
def test_clock_copy_passes_draft_work_timings(copy: str):
    assert not _CLOCK_COPY.search(copy)


def test_finance_and_analytics_roster_pack_is_skills_only(
    roster_by_name: dict[str, seed.RosterEntry],
):
    for name in FINANCE_AND_ANALYTICS_EXPERTS:
        assert roster_by_name[name]["bundled_skills"]
        assert roster_by_name[name]["preloads"] == []


@pytest.mark.asyncio(loop_scope="session")
async def test_upsert_template_refuses_a_fourth_day_one_row_before_writing(
    roster_by_name: dict[str, seed.RosterEntry],
):
    maria = roster_by_name["Maria"]
    too_many = maria.copy()
    # Not the shipped "Maria": refuse_to_seed_the_live_roster guards that key
    # and name.
    suffix = uuid.uuid4().hex[:8]
    too_many["key"] = f"maria-{suffix}"
    too_many["name"] = f"Maria {suffix}"
    # One past the cap, however many rows the roster currently gives her —
    # deriving the list from len(maria["day_one"]) + 1 made this test pass
    # silently (and then fail on a MagicMock await) the moment her row count
    # dropped below the cap. The row is our own, not her catalog copy.
    row = ExpertDayOneItem(title="A brief before the draft", timing="day 1")
    too_many["day_one"] = [row] * (EXPERT_DAY_ONE_MAX_ITEMS + 1)

    with (
        patch.object(prisma.models.Expert, "prisma") as expert_client,
        pytest.raises(pydantic.ValidationError),
    ):
        await seed._upsert_template(too_many, None)
    expert_client.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_roster_preloads_resolve_and_hire_installs_cleanly(
    server: SpinTestServer, fixture_roster: dict[str, seed.RosterEntry]
):
    """Launch acceptance gate against the real checked-in store assets: every
    ROSTER preload slug resolves to the exact StoreListingVersion the CSV
    ships, each persona's template carries exactly its preloads, and hiring
    installs all of them with zero failed preloads. A fictional or renamed
    ROSTER slug fails the asset lookup instead of being papered over by a
    synthetic listing."""
    expected = await _load_roster_store_assets()

    for slug, version_id in expected.items():
        assert await seed._resolve_active_version_id(slug) == version_id, slug

    await seed.seed_roster(list(fixture_roster.values()))
    # The seed writes drafts too, and list_templates hides them.
    template_ids = await _seeded_template_ids_of(fixture_roster)
    templates = {
        t.name: t for t in await experts_db.list_all_templates() if t.id in template_ids
    }
    for entry in fixture_roster.values():
        expected_versions = {expected[p["slug"]] for p in entry["preloads"]}
        assert len(expected_versions) == len(entry["preloads"])
        assert templates[entry["name"]].day_one == entry["day_one"]
        assert {
            w.store_listing_version_id for w in templates[entry["name"]].workflows
        } == expected_versions

    # Fresh users keep every hire below the active-expert cap. Reusing fixture
    # users would also make hire_expert return old copies and skip preloads.
    # Drafts are hired the way staff hire them, with every flag on.
    with patch.object(visibility, "is_flag_key_enabled", AsyncMock(return_value=True)):
        results = await _hire_roster_and_assert_preloads(
            fixture_roster, templates, expected
        )

    # Each hire schedules exactly the cadences its template declares.
    for persona, entry in fixture_roster.items():
        installed = {
            w.store_listing_version_id: w.schedule_cron
            for w in results[persona].expert.workflows
        }
        declared = {expected[p["slug"]]: p["cron"] for p in entry["preloads"]}
        assert installed == declared, persona
    assert all(result.expert.day_one == [] for result in results.values())


@pytest.mark.asyncio(loop_scope="session")
async def test_roster_slug_resolution_rejects_impostor_creator(
    server: SpinTestServer,
):
    expected = await _load_roster_store_assets()
    slug = "automated-blog-writer"
    impostor_version_id = await _seed_store_listing(server)
    impostor_listing = await prisma.models.StoreListing.prisma().find_first(
        where={"activeVersionId": impostor_version_id}
    )
    assert impostor_listing is not None
    await prisma.models.StoreListing.prisma().update(
        where={"id": impostor_listing.id}, data={"slug": slug}
    )

    resolved = await seed._resolve_active_version_id(slug)

    assert resolved == expected[slug]
    assert resolved != impostor_version_id


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_clears_removed_cadences_on_hired_copies(server: SpinTestServer):
    """Hires made before the single-cadence decision still carry the removed
    template cadences with live scheduler jobs; the seed's migration must
    delete the job (owner-scoped) and clear the row, while a user-customized
    cadence on the same listing is left alone."""
    expected = await _load_roster_store_assets()
    removed_slug, removed_cron = seed.REMOVED_TEMPLATE_CADENCES[0]
    owner = await _create_seed_user()
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(owner.id, template.id, None)
    legacy = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": expected[removed_slug],
            "scheduleCron": removed_cron,
            "scheduleId": "sched-legacy",
        }
    )
    custom = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": expected["lead-finder-local-businesses"],
            "scheduleCron": "0 12 * * 1",
            "scheduleId": "sched-custom",
        }
    )
    sched = AsyncMock()
    sched.get_execution_schedules = AsyncMock(
        return_value=[
            SimpleNamespace(id="sched-legacy"),
            SimpleNamespace(id="sched-custom"),
        ]
    )
    sched.delete_schedule = AsyncMock()
    with patch.object(seed, "get_scheduler_client", return_value=sched):
        assert await seed._clear_removed_cadences() >= 1

    sched.delete_schedule.assert_any_await("sched-legacy", user_id=owner.id)
    deleted_ids = [c.args[0] for c in sched.delete_schedule.await_args_list]
    assert "sched-custom" not in deleted_ids
    legacy_after = await prisma.models.ExpertWorkflow.prisma().find_unique(
        where={"id": legacy.id}
    )
    assert legacy_after is not None
    assert legacy_after.scheduleId is None
    assert legacy_after.scheduleCron is None
    custom_after = await prisma.models.ExpertWorkflow.prisma().find_unique(
        where={"id": custom.id}
    )
    assert custom_after is not None
    assert custom_after.scheduleId == "sched-custom"
    assert custom_after.scheduleCron == "0 12 * * 1"


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_clears_removed_cadences_without_live_jobs(server: SpinTestServer):
    expected = await _load_roster_store_assets()
    removed_slug, removed_cron = seed.REMOVED_TEMPLATE_CADENCES[0]
    template = await _seed_template(name="Maria", preload_listings=[])
    owner_without_id = await _create_seed_user()
    owner_with_missing_job = await _create_seed_user()
    hired_without_id = await experts_db.hire_expert(
        owner_without_id.id, template.id, None
    )
    hired_with_missing_job = await experts_db.hire_expert(
        owner_with_missing_job.id, template.id, None
    )
    without_id = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired_without_id.expert.id,
            "storeListingVersionId": expected[removed_slug],
            "scheduleCron": removed_cron,
        }
    )
    with_missing_job = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired_with_missing_job.expert.id,
            "storeListingVersionId": expected[removed_slug],
            "scheduleCron": removed_cron,
            "scheduleId": "already-gone",
        }
    )
    scheduler = AsyncMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[])
    scheduler.delete_schedule = AsyncMock()

    with patch.object(seed, "get_scheduler_client", return_value=scheduler):
        assert await seed._clear_removed_cadences() >= 2

    scheduler.get_execution_schedules.assert_awaited_once_with(
        user_id=owner_with_missing_job.id, kind="graph", include_paused=True
    )
    scheduler.delete_schedule.assert_not_awaited()
    for workflow_id in (without_id.id, with_missing_job.id):
        row = await prisma.models.ExpertWorkflow.prisma().find_unique(
            where={"id": workflow_id}
        )
        assert row is not None
        assert row.scheduleId is None
        assert row.scheduleCron is None


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_deletes_a_paused_removed_cadence_job(server: SpinTestServer):
    """A paused expert's job is listed only with include_paused; missed, the
    seed cleared the row and left the job in the scheduler with no workflow."""
    expected = await _load_roster_store_assets()
    removed_slug, removed_cron = seed.REMOVED_TEMPLATE_CADENCES[0]
    owner = await _create_seed_user()
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(owner.id, template.id, None)
    row = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": expected[removed_slug],
            "scheduleCron": removed_cron,
            "scheduleId": "sched-paused",
        }
    )
    paused = [SimpleNamespace(id="sched-paused")]
    sched = AsyncMock()
    sched.get_execution_schedules = AsyncMock(
        side_effect=lambda **query: paused if query.get("include_paused") else []
    )
    sched.delete_schedule = AsyncMock()
    with patch.object(seed, "get_scheduler_client", return_value=sched):
        await seed._clear_removed_cadences()

    sched.delete_schedule.assert_any_await("sched-paused", user_id=owner.id)
    cleared = await prisma.models.ExpertWorkflow.prisma().find_unique(
        where={"id": row.id}
    )
    assert cleared is not None
    assert (cleared.scheduleId, cleared.scheduleCron) == (None, None)


@pytest.mark.parametrize("cron", ["40 7 * * *", "0 8 * * 1"])
@pytest.mark.asyncio(loop_scope="session")
async def test_seed_takes_the_newsletter_off_setup_needed_for_existing_hires(
    server: SpinTestServer, cron: str
):
    """Frankie (daily) and Nadia (Mondays) hires kept the newsletter's cadence
    with no schedule, because it needs inputs and a sign-in nobody gave, so
    "Setup needed" listed it; the next seed run clears it and keeps the workflow."""
    expected = await _load_roster_store_assets()
    newsletter = expected["personalized-morning-coffee-newsletter"]
    owner = await _create_seed_user()
    template = await _seed_template(
        name="Frankie", preload_listings=[newsletter], preload_crons={newsletter: cron}
    )
    scheduler = AsyncMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[])
    with (
        patch.object(scheduling, "get_scheduler_client", return_value=scheduler),
        patch.object(seed, "get_scheduler_client", return_value=scheduler),
    ):
        hired = await experts_db.hire_expert(owner.id, template.id, None)
        [workflow] = hired.expert.workflows
        assert (workflow.schedule_cron, workflow.schedule_id) == (cron, None)
        listed = await expert_setup.list_setup_items(owner.id)
        assert {"Your Email Address"} <= {
            name
            for item in listed
            if item.workflow_id == workflow.id
            for name in item.missing_inputs
        }

        await seed._clear_removed_cadences()

        assert not [
            item
            for item in await expert_setup.list_setup_items(owner.id)
            if item.workflow_id == workflow.id
        ]
    scheduler.add_execution_schedule.assert_not_awaited()
    row = await prisma.models.ExpertWorkflow.prisma().find_unique(
        where={"id": workflow.id}
    )
    assert row is not None
    assert row.scheduleCron is None
    assert row.libraryAgentId is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_keeps_a_newsletter_schedule_the_owner_set_up(
    server: SpinTestServer,
):
    """A newsletter only gets a schedule once its owner sets it up, and
    re-timing changes only the scheduler job, so the row keeps the old cron.
    The job and the row both stay."""
    expected = await _load_roster_store_assets()
    owner = await _create_seed_user()
    template = await _seed_template(name="Frankie", preload_listings=[])
    hired = await experts_db.hire_expert(owner.id, template.id, None)
    row = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": expected["personalized-morning-coffee-newsletter"],
            "scheduleCron": "40 7 * * *",
            "scheduleId": "sched-owner",
        }
    )
    sched = AsyncMock()
    sched.get_execution_schedules = AsyncMock(
        return_value=[SimpleNamespace(id="sched-owner")]
    )
    sched.delete_schedule = AsyncMock()
    with patch.object(seed, "get_scheduler_client", return_value=sched):
        await seed._clear_removed_cadences()

    sched.delete_schedule.assert_not_awaited()
    kept = await prisma.models.ExpertWorkflow.prisma().find_unique(where={"id": row.id})
    assert kept is not None
    assert (kept.scheduleCron, kept.scheduleId) == ("40 7 * * *", "sched-owner")


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_clears_removed_cadence_after_listing_version_rotation(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    previous_version_id = await _seed_store_listing(server)
    await _transfer_listing_to_official_creator(previous_version_id)
    listing = await prisma.models.StoreListing.prisma().find_first(
        where={"activeVersionId": previous_version_id}
    )
    previous = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": previous_version_id}
    )
    assert listing is not None
    assert previous is not None

    current = await prisma.models.StoreListingVersion.prisma().create(
        data={
            "version": previous.version + 1,
            "agentGraphId": previous.agentGraphId,
            "agentGraphVersion": previous.agentGraphVersion,
            "name": previous.name,
            "subHeading": previous.subHeading,
            "imageUrls": previous.imageUrls,
            "description": previous.description,
            "categories": previous.categories,
            "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
            "storeListingId": listing.id,
            "organizationId": previous.organizationId,
            "teamId": previous.teamId,
        }
    )
    await prisma.models.StoreListing.prisma().update(
        where={"id": listing.id}, data={"activeVersionId": current.id}
    )

    removed_cron = "0 9 * * 1"
    monkeypatch.setattr(
        seed, "REMOVED_TEMPLATE_CADENCES", [(listing.slug, removed_cron)]
    )
    owner = await _create_seed_user()
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(owner.id, template.id, None)
    legacy = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": previous_version_id,
            "scheduleCron": removed_cron,
            "scheduleId": "sched-previous-version",
        }
    )
    sched = AsyncMock()
    sched.get_execution_schedules = AsyncMock(
        return_value=[SimpleNamespace(id="sched-previous-version")]
    )
    sched.delete_schedule = AsyncMock()

    with patch.object(seed, "get_scheduler_client", return_value=sched):
        assert await seed._clear_removed_cadences() == 1

    sched.delete_schedule.assert_awaited_once_with(
        "sched-previous-version", user_id=owner.id
    )
    legacy_after = await prisma.models.ExpertWorkflow.prisma().find_unique(
        where={"id": legacy.id}
    )
    assert legacy_after is not None
    assert legacy_after.scheduleId is None
    assert legacy_after.scheduleCron is None


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_clears_removed_cadence_on_soft_deleted_listing(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    """Soft-deleting the listing must not strand the schedule: the hired copy
    still fires the removed cron, so the migration has to reach it even though
    the listing is gone from the marketplace."""
    version_id = await _seed_store_listing(server)
    await _transfer_listing_to_official_creator(version_id)
    listing = await prisma.models.StoreListing.prisma().find_first(
        where={"activeVersionId": version_id}
    )
    assert listing is not None
    await prisma.models.StoreListing.prisma().update(
        where={"id": listing.id}, data={"isDeleted": True}
    )

    removed_cron = "0 9 * * 1"
    monkeypatch.setattr(
        seed, "REMOVED_TEMPLATE_CADENCES", [(listing.slug, removed_cron)]
    )
    owner = await _create_seed_user()
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(owner.id, template.id, None)
    legacy = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": version_id,
            "scheduleCron": removed_cron,
            "scheduleId": "sched-soft-deleted-listing",
        }
    )
    sched = AsyncMock()
    sched.get_execution_schedules = AsyncMock(
        return_value=[SimpleNamespace(id="sched-soft-deleted-listing")]
    )
    sched.delete_schedule = AsyncMock()

    with patch.object(seed, "get_scheduler_client", return_value=sched):
        assert await seed._clear_removed_cadences() == 1

    sched.delete_schedule.assert_awaited_once_with(
        "sched-soft-deleted-listing", user_id=owner.id
    )
    legacy_after = await prisma.models.ExpertWorkflow.prisma().find_unique(
        where={"id": legacy.id}
    )
    assert legacy_after is not None
    assert legacy_after.scheduleId is None
    assert legacy_after.scheduleCron is None


@pytest.mark.asyncio(loop_scope="session")
async def test_delete_live_schedule_updates_owner_cache():
    scheduler = AsyncMock()
    scheduler.get_execution_schedules = AsyncMock(
        return_value=[SimpleNamespace(id="sched-shared")]
    )
    scheduler.delete_schedule = AsyncMock()
    live_by_owner: dict[str, set[str]] = {}

    with patch.object(seed, "get_scheduler_client", return_value=scheduler):
        assert await seed._delete_live_schedule(
            "owner-1", "sched-shared", live_by_owner
        )
        assert await seed._delete_live_schedule(
            "owner-1", "sched-shared", live_by_owner
        )

    scheduler.get_execution_schedules.assert_awaited_once_with(
        user_id="owner-1", kind="graph", include_paused=True
    )
    scheduler.delete_schedule.assert_awaited_once_with(
        "sched-shared", user_id="owner-1"
    )
    assert live_by_owner == {"owner-1": set()}


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_preserves_cadence_when_schedule_delete_fails(
    server: SpinTestServer,
):
    """A scheduler failure must keep scheduleId/scheduleCron on the hired row
    so the next seed run retries — clearing first would leave the live job
    firing with nothing pointing at it. The retry then clears the row."""
    expected = await _load_roster_store_assets()
    removed_slug, removed_cron = seed.REMOVED_TEMPLATE_CADENCES[0]
    owner = await _create_seed_user()
    template = await _seed_template(name="Frankie", preload_listings=[])
    hired = await experts_db.hire_expert(owner.id, template.id, None)
    row = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": expected[removed_slug],
            "scheduleCron": removed_cron,
            "scheduleId": "sched-stuck",
        }
    )
    broken = AsyncMock()
    broken.get_execution_schedules = AsyncMock(
        return_value=[SimpleNamespace(id="sched-stuck")]
    )
    broken.delete_schedule = AsyncMock(side_effect=RuntimeError("scheduler down"))
    with patch.object(seed, "get_scheduler_client", return_value=broken):
        await seed._clear_removed_cadences()

    stuck = await prisma.models.ExpertWorkflow.prisma().find_unique(
        where={"id": row.id}
    )
    assert stuck is not None
    assert stuck.scheduleId == "sched-stuck"
    assert stuck.scheduleCron == removed_cron

    healed = AsyncMock()
    healed.get_execution_schedules = AsyncMock(
        return_value=[SimpleNamespace(id="sched-stuck")]
    )
    healed.delete_schedule = AsyncMock()
    with patch.object(seed, "get_scheduler_client", return_value=healed):
        await seed._clear_removed_cadences()

    healed.delete_schedule.assert_any_await("sched-stuck", user_id=owner.id)
    cleared = await prisma.models.ExpertWorkflow.prisma().find_unique(
        where={"id": row.id}
    )
    assert cleared is not None
    assert cleared.scheduleId is None
    assert cleared.scheduleCron is None


@pytest.mark.asyncio(loop_scope="session")
async def test_list_experts_includes_last_run(server: SpinTestServer, test_user):
    """The /team card needs last-run status: the latest expert-attributed
    execution surfaces as last_run_at / last_run_status."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    wf = hired.expert.workflows[0]
    assert wf.library_agent_id is not None
    library_agent = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": wf.library_agent_id}
    )
    assert library_agent is not None
    await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "organizationId": "org-test",
            "agentGraphId": library_agent.agentGraphId,
            "agentGraphVersion": library_agent.agentGraphVersion,
            "userId": test_user.id,
            "executionStatus": prisma.enums.AgentExecutionStatus.COMPLETED,
            "expertId": hired.expert.id,
        }
    )

    experts = await experts_db.list_experts(test_user.id)
    me = next(e for e in experts if e.id == hired.expert.id)
    assert me.last_run_at is not None
    assert me.last_run_status == "COMPLETED"

    fetched = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert fetched is not None
    assert fetched.last_run_status == "COMPLETED"


@pytest.mark.asyncio(loop_scope="session")
async def test_last_run_with_a_failed_step_reports_failed(
    server: SpinTestServer, test_user
):
    """A step that fails without a typed reason (a bad credential) leaves the
    run COMPLETED with node_error_count > 0. The expert must report it as
    failed: the expert page and Home read last_run_status, and a failed run
    can never show done."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    wf = hired.expert.workflows[0]
    assert wf.library_agent_id is not None
    library_agent = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": wf.library_agent_id}
    )
    assert library_agent is not None
    await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "organizationId": "org-test",
            "agentGraphId": library_agent.agentGraphId,
            "agentGraphVersion": library_agent.agentGraphVersion,
            "userId": test_user.id,
            "executionStatus": prisma.enums.AgentExecutionStatus.COMPLETED,
            "expertId": hired.expert.id,
            "stats": SafeJson({"node_count": 1, "node_error_count": 1}),
        }
    )

    experts = await experts_db.list_experts(test_user.id)
    me = next(e for e in experts if e.id == hired.expert.id)
    assert me.last_run_status == "FAILED"

    fetched = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert fetched is not None
    assert fetched.last_run_status == "FAILED"

    runs = await experts_db.list_expert_runs(test_user.id, hired.expert.id)
    assert [run.status for run in runs] == ["failed"]


@pytest.mark.asyncio(loop_scope="session")
async def test_hired_workflows_order_by_created_at_then_id(
    server: SpinTestServer, test_user
):
    oldest_listing = await _seed_store_listing(server)
    earlier_listing = await _seed_store_listing(server)
    later_listing = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    now = datetime.now(timezone.utc)

    later_workflow = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": later_listing,
            "createdAt": now,
        }
    )
    earlier_workflow = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": earlier_listing,
            "createdAt": now,
        }
    )
    oldest_workflow = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": hired.expert.id,
            "storeListingVersionId": oldest_listing,
            "createdAt": now - timedelta(days=1),
        }
    )

    expected_workflows = sorted(
        [later_workflow, earlier_workflow, oldest_workflow],
        key=lambda workflow: (workflow.createdAt, workflow.id),
    )
    rehired = await experts_db.hire_expert(test_user.id, template.id, None)
    assert [workflow.id for workflow in rehired.expert.workflows] == [
        workflow.id for workflow in expected_workflows
    ]
    assert [
        workflow.store_listing_version_id for workflow in rehired.expert.workflows
    ] == [workflow.storeListingVersionId for workflow in expected_workflows]

    listed = next(
        expert
        for expert in await experts_db.list_experts(test_user.id)
        if expert.id == rehired.expert.id
    )
    assert [workflow.id for workflow in listed.workflows] == [
        workflow.id for workflow in expected_workflows
    ]
    assert [workflow.store_listing_version_id for workflow in listed.workflows] == [
        workflow.storeListingVersionId for workflow in expected_workflows
    ]


# Airtable: a provider the platform holds no credentials for, so a user has to
# connect it — which is what the profile's access list is for.
_AIRTABLE_BLOCK_ID = "f59b88a8-54ce-4676-a508-fd614b4e8dce"


@pytest.mark.asyncio(loop_scope="session")
async def test_template_workflow_chain_comes_from_the_listing_graph(
    server: SpinTestServer,
):
    """A template row has no LibraryAgent, so without the listing fallback the
    marketplace profile has neither a chain nor an access list to build."""
    slv_id = await _seed_store_listing(server, extra_block_ids=[_AIRTABLE_BLOCK_ID])
    template = await _seed_template(name="Maria", preload_listings=[slv_id])

    listed = next(t for t in await experts_db.list_templates() if t.id == template.id)

    workflow = listed.workflows[0]
    assert workflow.library_agent_id is None
    # The integration is the property the access list depends on: a fallback
    # that yielded only the input step would satisfy a non-empty chain.
    assert ("integration", "airtable") in [
        (item.kind, item.provider) for item in workflow.chain
    ]
    assert workflow.integration_providers == ["airtable"]


@pytest.mark.asyncio(loop_scope="session")
async def test_sync_preloads_updates_template_cadence(server: SpinTestServer):
    """Re-seeding must propagate roster cadence changes onto existing
    template preload rows — the old sync was create-only."""
    slv_id = await _seed_store_listing(server)
    # Resolution is creator-scoped, so the ad-hoc listing must belong to the
    # official creator for _sync_preloads to see it.
    await _transfer_listing_to_official_creator(slv_id)
    listing = await prisma.models.StoreListing.prisma().find_first(
        where={"activeVersionId": slv_id}
    )
    assert listing is not None
    template = await _seed_template(name="Frankie", preload_listings=[])
    entry: seed.RosterEntry = {
        "key": f"test-{uuid.uuid4().hex[:8]}",
        "name": template.name,
        "role": template.role,
        "job_title": "Marketing Manager",
        "tagline": "",
        "avatar_url": None,
        "bio": "",
        "bundled_skills": [],
        "categories": [],
        "identity": template.identity,
        "preloads": [{"slug": listing.slug, "cron": "40 7 * * *"}],
    }

    await seed._sync_preloads(template.id, entry)
    row = await prisma.models.ExpertWorkflow.prisma().find_first(
        where={"expertId": template.id, "storeListingVersionId": slv_id}
    )
    assert row is not None
    assert row.scheduleCron == "40 7 * * *"

    entry["preloads"] = [{"slug": listing.slug, "cron": "0 8 * * *"}]
    await seed._sync_preloads(template.id, entry)
    row = await prisma.models.ExpertWorkflow.prisma().find_first(
        where={"expertId": template.id, "storeListingVersionId": slv_id}
    )
    assert row is not None
    assert row.scheduleCron == "0 8 * * *"


@pytest.mark.asyncio(loop_scope="session")
async def test_sync_preloads_drops_workflows_the_roster_reassigned(
    server: SpinTestServer,
):
    """Moving a workflow to another persona must remove it from the losing
    template. The sync used to be create-only, so the row survived and every
    later hire still installed it."""
    kept_id = await _seed_store_listing(server)
    moved_id = await _seed_store_listing(server)
    for slv_id in (kept_id, moved_id):
        await _transfer_listing_to_official_creator(slv_id)
    kept = await prisma.models.StoreListing.prisma().find_first(
        where={"activeVersionId": kept_id}
    )
    moved = await prisma.models.StoreListing.prisma().find_first(
        where={"activeVersionId": moved_id}
    )
    assert kept is not None and moved is not None

    template = await _seed_template(name="Maria", preload_listings=[])
    entry: seed.RosterEntry = {
        "key": f"test-{uuid.uuid4().hex[:8]}",
        "name": template.name,
        "role": template.role,
        "job_title": "Marketing Manager",
        "tagline": "",
        "avatar_url": None,
        "bio": "",
        "bundled_skills": [],
        "categories": [],
        "identity": template.identity,
        "preloads": [
            {"slug": kept.slug, "cron": None},
            {"slug": moved.slug, "cron": None},
        ],
    }
    await seed._sync_preloads(template.id, entry)
    assert {
        w.storeListingVersionId
        for w in await prisma.models.ExpertWorkflow.prisma().find_many(
            where={"expertId": template.id}
        )
    } == {kept_id, moved_id}

    entry["preloads"] = [{"slug": kept.slug, "cron": None}]
    await seed._sync_preloads(template.id, entry)
    assert {
        w.storeListingVersionId
        for w in await prisma.models.ExpertWorkflow.prisma().find_many(
            where={"expertId": template.id}
        )
    } == {kept_id}


@pytest.mark.asyncio(loop_scope="session")
async def test_sync_preloads_keeps_rows_when_a_slug_does_not_resolve(
    server: SpinTestServer,
):
    """An unresolved slug leaves the wanted set incomplete, so pruning
    against it would delete a workflow the roster still assigns. The prune
    must be skipped rather than run on partial data."""
    slv_id = await _seed_store_listing(server)
    await _transfer_listing_to_official_creator(slv_id)
    listing = await prisma.models.StoreListing.prisma().find_first(
        where={"activeVersionId": slv_id}
    )
    assert listing is not None

    template = await _seed_template(name="Maria", preload_listings=[])
    entry: seed.RosterEntry = {
        "key": f"test-{uuid.uuid4().hex[:8]}",
        "name": template.name,
        "role": template.role,
        "job_title": "Marketing Manager",
        "tagline": "",
        "avatar_url": None,
        "bio": "",
        "bundled_skills": [],
        "categories": [],
        "identity": template.identity,
        "preloads": [{"slug": listing.slug, "cron": None}],
    }
    await seed._sync_preloads(template.id, entry)

    entry["preloads"] = [{"slug": "no-such-listing-anywhere", "cron": None}]
    await seed._sync_preloads(template.id, entry)
    assert {
        w.storeListingVersionId
        for w in await prisma.models.ExpertWorkflow.prisma().find_many(
            where={"expertId": template.id}
        )
    } == {slv_id}


@pytest.mark.asyncio(loop_scope="session")
async def test_rescope_moves_untouched_hires_and_spares_edited_ones(
    server: SpinTestServer, test_user, other_user, monkeypatch
):
    """A rescope must reach hires that never diverged, and only those.

    On a rescoped template the presentation and the persona move in one
    write, so an edited hire keeps the old bio as well as the old role —
    rather than advertising the new scope while behaving like the old one."""
    old_role, old_identity = "Marketing", "You are Maria, a generalist."
    template = await prisma.models.Expert.prisma().create(
        data={
            "name": f"Maria {uuid.uuid4().hex[:8]}",
            "role": old_role,
            "identity": old_identity,
            "tagline": "Does all of marketing.",
            "isTemplate": True,
        }
    )
    _seeded_template_ids.append(template.id)
    untouched = await experts_db.hire_expert(test_user.id, template.id, None)
    edited = await experts_db.hire_expert(other_user.id, template.id, None)
    await prisma.models.Expert.prisma().update(
        where={"id": edited.expert.id},
        data={"identity": "You are Maria, and you only do webinars."},
    )

    monkeypatch.setattr(
        seed,
        "RESCOPED_TEMPLATES",
        [
            {
                "name": template.name,
                "old_role": old_role,
                "old_identity": old_identity,
            }
        ],
    )
    rescoped = await prisma.models.Expert.prisma().update(
        where={"id": template.id},
        data={
            "role": "SEO & Content",
            "identity": "You are Maria, an SEO lead.",
            "tagline": "Takes a keyword from brief to article.",
        },
    )
    assert rescoped is not None
    assert await seed._backfill_hired_copies(rescoped, template) == 1

    moved = await prisma.models.Expert.prisma().find_unique(
        where={"id": untouched.expert.id}
    )
    assert moved is not None
    assert (moved.role, moved.identity) == (
        "SEO & Content",
        "You are Maria, an SEO lead.",
    )
    assert moved.tagline == "Takes a keyword from brief to article."

    spared = await prisma.models.Expert.prisma().find_unique(
        where={"id": edited.expert.id}
    )
    assert spared is not None
    assert spared.identity == "You are Maria, and you only do webinars."
    assert spared.role == old_role
    # The edit spares the whole persona, presentation included: a hire that
    # still behaves like the generalist must not advertise the new scope.
    assert spared.tagline == "Does all of marketing."

    # A later cosmetic edit still reaches the hire the rescope already moved,
    # which no longer matches the old role and identity.
    refreshed_template = await prisma.models.Expert.prisma().update(
        where={"id": template.id}, data={"tagline": "Briefs, drafts, and page copy."}
    )
    assert refreshed_template is not None
    assert await seed._backfill_hired_copies(refreshed_template, rescoped) == 1
    moved_again = await prisma.models.Expert.prisma().find_unique(
        where={"id": untouched.expert.id}
    )
    assert moved_again is not None
    assert moved_again.tagline == "Briefs, drafts, and page copy."


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_roster_rescopes_untouched_hires_and_spares_edited_ones(
    server: SpinTestServer, test_user, other_user, monkeypatch
):
    """The same guarantee through the entry point that production runs.

    The helper test drives ``_backfill_hired_copies`` directly; this one goes
    through ``seed_roster`` so a future split back into two passes — one
    pushing presentation to everyone, one moving only the untouched — fails
    here rather than shipping half-migrated hires."""
    entry = _roster_entry()
    assert await seed.seed_roster([entry]) == {
        "created": [entry["key"]],
        "updated": [],
        "retired": [],
    }
    template_id = (await _templates_by_key([entry["key"]]))[entry["key"]].id
    _seeded_template_ids.append(template_id)
    untouched = await experts_db.hire_expert(test_user.id, template_id, None)
    edited = await experts_db.hire_expert(other_user.id, template_id, None)
    await prisma.models.Expert.prisma().update(
        where={"id": edited.expert.id}, data={"role": "Webinars"}
    )

    rescoped_entry: seed.RosterEntry = {
        **entry,
        "role": "SEO & Content",
        "job_title": "SEO Content Writer",
        "identity": "You are Maria, an SEO lead.",
        "tagline": "Takes a keyword from brief to article.",
        "bio": "Maria is an SEO and content strategist.",
    }
    monkeypatch.setattr(
        seed,
        "RESCOPED_TEMPLATES",
        [
            {
                "name": entry["name"],
                "old_role": entry["role"],
                "old_identity": entry["identity"],
            }
        ],
    )
    assert (await seed.seed_roster([rescoped_entry]))["updated"] == [entry["key"]]
    assert (await _templates_by_key([entry["key"]]))[entry["key"]].id == template_id

    moved = await prisma.models.Expert.prisma().find_unique(
        where={"id": untouched.expert.id}
    )
    assert moved is not None
    assert moved.role == "SEO & Content"
    assert moved.identity == "You are Maria, an SEO lead."
    assert moved.bio == "Maria is an SEO and content strategist."

    spared = await prisma.models.Expert.prisma().find_unique(
        where={"id": edited.expert.id}
    )
    assert spared is not None
    assert spared.role == "Webinars"
    assert spared.identity == entry["identity"]
    assert spared.bio == entry["bio"]
    assert spared.tagline == entry["tagline"]


def test_rescoped_templates_name_real_roster_entries(
    real_roster: list[seed.RosterEntry],
):
    """A rescope entry whose name drifts from the roster silently stops
    matching, leaving the hires it was written for behind."""
    names = {entry["name"] for entry in real_roster}
    for rescope in seed.RESCOPED_TEMPLATES:
        assert rescope["name"] in names, rescope["name"]
        entry = next(e for e in real_roster if e["name"] == rescope["name"])
        # The persona must actually move; the role may stay (Max kept "Sales"
        # when the senior package replaced his identity).
        assert rescope["old_identity"] != entry["identity"], rescope["name"]


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_backfills_presentation_fields_onto_hired_copies(
    server: SpinTestServer, test_user
):
    """A re-seed must reach experts hired before the roster changed."""
    # Unique name so no same-named template left behind by another test in
    # the shared session DB can be mistaken for this one.
    template = await _seed_template(
        name=f"Maria {uuid.uuid4().hex[:8]}", preload_listings=[]
    )
    hired = await experts_db.hire_expert(test_user.id, template.id, "My Maria")
    assert hired.expert.avatar_url is None
    assert hired.expert.bio is None
    assert hired.expert.skills == []
    # The owner's own edits after hire, which no re-seed may touch.
    await prisma.models.Expert.prisma().update(
        where={"id": hired.expert.id},
        data={"skills": ["Customer interviews"], "avatarUrl": "/avatars/mine.svg"},
    )

    entry = _roster_entry(
        name=template.name,
        role=template.role,
        job_title="Marketing Manager",
        tagline="Refreshed tagline",
        bio="Maria is a senior marketing strategist.",
        identity=template.identity,
        day_one=[ExpertDayOneItem(title="Social listening on your brand")],
    )
    refreshed_template = await seed._upsert_template(entry, template)
    assert refreshed_template.id == template.id
    assert refreshed_template.templateKey == entry["key"]
    assert refreshed_template.dayOne == [
        {"title": "Social listening on your brand", "description": "", "timing": ""}
    ]
    assert await seed._backfill_hired_copies(refreshed_template, template) == 1

    refreshed = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert refreshed is not None
    assert refreshed.job_title == "Marketing Manager"
    assert refreshed.tagline == "Refreshed tagline"
    assert refreshed.bio == "Maria is a senior marketing strategist."
    assert refreshed.categories == ["marketing"]
    # A user's rename, skill list and avatar survive the refresh: the
    # template's skills neither replace the owner's nor get merged back into
    # them, and its avatar never reaches a hire at all.
    assert refreshed.skills == ["Customer interviews"]
    assert refreshed.avatar_url == "/avatars/mine.svg"
    assert refreshed.name == "My Maria"
    # Day one stays on the template; the backfill must not copy it onto hires.
    assert refreshed.day_one == []


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_roster_keeps_an_owner_set_avatar(
    server: SpinTestServer, test_user, monkeypatch
):
    """An owner picks their hire's avatar, and no re-seed may take it back.

    Driven through ``seed_roster`` rather than the helper, so a later pass
    that pushes avatars separately fails here rather than silently resetting
    every hire that ever set one."""
    entry = _roster_entry()
    assert await seed.seed_roster([entry]) == {
        "created": [entry["key"]],
        "updated": [],
        "retired": [],
    }
    template_id = (await _templates_by_key([entry["key"]]))[entry["key"]].id
    _seeded_template_ids.append(template_id)
    hired = await experts_db.hire_expert(test_user.id, template_id, None)
    assert (
        hired.expert.avatar_url
        == "/autogpt-characters/v1.1/expert-maria/neutral/128.webp"
    )
    await experts_db.update_avatar(test_user.id, hired.expert.id, "/avatars/mine.svg")

    refreshed_entry: seed.RosterEntry = {
        **entry,
        "avatar_url": "/experts/maria-refreshed.svg",
        "tagline": "Takes a keyword from brief to article.",
    }
    assert (await seed.seed_roster([refreshed_entry]))["updated"] == [entry["key"]]
    assert (await _templates_by_key([entry["key"]]))[entry["key"]].id == template_id

    refreshed = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert refreshed is not None
    assert refreshed.avatar_url == "/avatars/mine.svg"
    assert refreshed.tagline == "Takes a keyword from brief to article."


# ─── Pods ──────────────────────────────────────────────────────────────


def _pod_name(prefix: str = "Pod") -> str:
    """Unique per call: pods are unique per (user, name) and the fixed test
    user's pods persist across tests and reruns."""
    return f"{prefix} {uuid.uuid4().hex[:8]}"


@pytest.mark.asyncio(loop_scope="session")
async def test_create_pod_and_assign_membership(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    name = _pod_name("Growth")
    pod = await experts_db.create_pod(test_user.id, name)
    assigned = await experts_db.assign_pod(test_user.id, hired.expert.id, pod.id)
    assert assigned.pod_id == pod.id

    pods = await experts_db.list_pods(test_user.id)
    matching = [p for p in pods if p.id == pod.id]
    assert len(matching) == 1
    assert matching[0].name == name
    # Membership is read off the expert list, not the pod payload.
    experts = await experts_db.list_experts(test_user.id)
    assert {e.id for e in experts if e.pod_id == pod.id} == {hired.expert.id}


@pytest.mark.asyncio(loop_scope="session")
async def test_create_pod_duplicate_name_raises(server: SpinTestServer, test_user):
    name = _pod_name("Growth")
    await experts_db.create_pod(test_user.id, name)
    with pytest.raises(experts_db.ExpertPodNameTakenError):
        await experts_db.create_pod(test_user.id, name)


@pytest.mark.asyncio(loop_scope="session")
async def test_create_pod_rejects_past_the_per_user_cap(
    server: SpinTestServer, test_user, monkeypatch: pytest.MonkeyPatch
):
    """The cap counts only the caller's own pods, so it is user-scoped."""
    # The fixed test user's pods persist across tests, so pin the cap one above
    # whatever is already there rather than assuming an empty slate.
    existing = len(await experts_db.list_pods(test_user.id))
    monkeypatch.setattr(experts_db, "MAX_PODS_PER_USER", existing + 1)

    await experts_db.create_pod(test_user.id, _pod_name("Capped"))
    with pytest.raises(experts_db.ExpertPodLimitReachedError):
        await experts_db.create_pod(test_user.id, _pod_name("Overflow"))


@pytest.mark.asyncio(loop_scope="session")
async def test_pod_names_unique_per_user_not_globally(
    server: SpinTestServer, test_user, other_user
):
    name = _pod_name("Shared")
    mine = await experts_db.create_pod(test_user.id, name)
    theirs = await experts_db.create_pod(other_user.id, name)
    assert mine.id != theirs.id


@pytest.mark.asyncio(loop_scope="session")
async def test_list_pods_is_user_scoped(server: SpinTestServer, test_user, other_user):
    mine = await experts_db.create_pod(test_user.id, _pod_name("Mine"))
    theirs = await experts_db.create_pod(other_user.id, _pod_name("Theirs"))

    pod_ids = {p.id for p in await experts_db.list_pods(test_user.id)}
    assert mine.id in pod_ids
    assert theirs.id not in pod_ids


@pytest.mark.asyncio(loop_scope="session")
async def test_list_pods_uses_creation_order(server: SpinTestServer, test_user):
    now = datetime.now(timezone.utc)
    # Pods belong to an organization; these are in the user's personal one.
    organization_id, _ = await orgs_db.get_user_default_team(test_user.id)
    later = await prisma.models.ExpertPod.prisma().create(
        data={
            "userId": test_user.id,
            "name": _pod_name("Later"),
            "createdAt": now + timedelta(days=1),
            "organizationId": organization_id,
        }
    )
    earlier = await prisma.models.ExpertPod.prisma().create(
        data={
            "userId": test_user.id,
            "name": _pod_name("Earlier"),
            "createdAt": now,
            "organizationId": organization_id,
        }
    )

    ordered_ids = [
        pod.id
        for pod in await experts_db.list_pods(test_user.id)
        if pod.id in {earlier.id, later.id}
    ]
    assert ordered_ids == [earlier.id, later.id]


@pytest.mark.asyncio(loop_scope="session")
async def test_assign_pod_rejects_other_users_pod(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    foreign_pod = await experts_db.create_pod(other_user.id, _pod_name("Theirs"))

    with pytest.raises(experts_db.ExpertPodNotFoundError):
        await experts_db.assign_pod(test_user.id, hired.expert.id, foreign_pod.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_assign_pod_rejects_other_users_expert(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    their_hire = await experts_db.hire_expert(other_user.id, template.id, None)
    pod = await experts_db.create_pod(test_user.id, _pod_name("Growth"))

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.assign_pod(test_user.id, their_hire.expert.id, pod.id)

    theirs = await experts_db.get_expert(other_user.id, their_hire.expert.id)
    assert theirs is not None
    assert theirs.pod_id is None


@pytest.mark.asyncio(loop_scope="session")
async def test_assign_pod_rejects_template_expert(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    pod = await experts_db.create_pod(test_user.id, _pod_name("Growth"))

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.assign_pod(test_user.id, template.id, pod.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_assign_pod_rejects_archived_expert(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)
    pod = await experts_db.create_pod(test_user.id, _pod_name("Growth"))

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.assign_pod(test_user.id, hired.expert.id, pod.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_assign_pod_unknown_expert_raises(server: SpinTestServer, test_user):
    pod = await experts_db.create_pod(test_user.id, _pod_name("Growth"))
    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.assign_pod(test_user.id, "does-not-exist", pod.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_assign_pod_none_detaches(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    pod = await experts_db.create_pod(test_user.id, _pod_name("Growth"))
    await experts_db.assign_pod(test_user.id, hired.expert.id, pod.id)

    detached = await experts_db.assign_pod(test_user.id, hired.expert.id, None)
    assert detached.pod_id is None


@pytest.mark.asyncio(loop_scope="session")
async def test_assign_pod_moves_between_pods(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    first_pod = await experts_db.create_pod(test_user.id, _pod_name("First"))
    second_pod = await experts_db.create_pod(test_user.id, _pod_name("Second"))
    await experts_db.assign_pod(test_user.id, hired.expert.id, first_pod.id)

    moved = await experts_db.assign_pod(test_user.id, hired.expert.id, second_pod.id)

    assert moved.pod_id == second_pod.id


@pytest.mark.asyncio(loop_scope="session")
async def test_assign_pod_deleted_concurrently_raises_not_found(
    server: SpinTestServer, test_user
):
    """A pod deleted between the ownership check and the update must surface
    as not-found, not a foreign-key 500."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    pod = await experts_db.create_pod(test_user.id, _pod_name("Growth"))

    real_find_first = prisma.models.ExpertPod.prisma().find_first

    async def find_then_delete(*args, **kwargs):
        row = await real_find_first(*args, **kwargs)
        await prisma.models.ExpertPod.prisma().delete(where={"id": pod.id})
        return row

    with (
        patch.object(
            prisma.models.ExpertPod.prisma().__class__,
            "find_first",
            side_effect=find_then_delete,
        ),
        pytest.raises(experts_db.ExpertPodNotFoundError),
    ):
        await experts_db.assign_pod(test_user.id, hired.expert.id, pod.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_deleting_pod_detaches_its_experts(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    pod = await experts_db.create_pod(test_user.id, _pod_name("Growth"))
    await experts_db.assign_pod(test_user.id, hired.expert.id, pod.id)

    await prisma.models.ExpertPod.prisma().delete(where={"id": pod.id})

    refreshed = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert refreshed is not None
    assert refreshed.pod_id is None


# ─── Work surface: run composition (pure, no DB) ────────────────────────


def _run_execution(**overrides) -> SimpleNamespace:
    values = {
        "id": "exec-1",
        "agentGraphId": "graph-1",
        "executionStatus": "COMPLETED",
        "startedAt": None,
        "endedAt": None,
        "stats": None,
        # Ran in a team of an organization.
        "organizationId": "org-1",
        "teamId": "team-1",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _run_workflow(name: str = "SEO Blog Writer") -> SimpleNamespace:
    return SimpleNamespace(
        libraryAgentId="library-agent-1",
        LibraryAgent=None,
        StoreListingVersion=SimpleNamespace(name=name),
    )


def _library_run_workflow(name: str, graph_name: str | None) -> SimpleNamespace:
    """A library-only workflow row: no listing, so the name comes from the
    library agent — or from its graph when the agent was never published."""
    return SimpleNamespace(
        libraryAgentId="library-agent-1",
        LibraryAgent=SimpleNamespace(
            name=name,
            description=None,
            AgentGraph=SimpleNamespace(name=graph_name, description=None),
        ),
        StoreListingVersion=None,
    )


def test_to_expert_run_uses_workflow_name_and_deep_link():
    run = experts_db._to_expert_run(
        _run_execution(), _run_workflow(), "table", "result", needs_review=True
    )
    assert run.execution_id == "exec-1"
    assert run.agent_name == "SEO Blog Writer"
    assert run.output_type == "table"
    assert run.output_key == "result"
    assert run.needs_review is True
    # Opened in the run's own organization and team.
    assert run.link == (
        "/library/agents/library-agent-1?organizationId=org-1&teamId=team-1"
        "&activeTab=runs&activeItem=exec-1"
    )


def test_to_expert_run_reports_how_the_run_started():
    manual = experts_db._to_expert_run(
        _run_execution(), _run_workflow(), "table", "result", needs_review=False
    )
    scheduled = experts_db._to_expert_run(
        _run_execution(AgentPreset=SimpleNamespace(webhookId=None)),
        _run_workflow(),
        "table",
        "result",
        needs_review=False,
    )
    triggered = experts_db._to_expert_run(
        _run_execution(AgentPreset=SimpleNamespace(webhookId="wh-1")),
        _run_workflow(),
        "table",
        "result",
        needs_review=False,
    )
    assert manual.source == "manual"
    assert scheduled.source == "scheduled"
    assert triggered.source == "trigger"


@pytest.mark.parametrize(
    "execution_status",
    [
        prisma.enums.AgentExecutionStatus.FAILED,
        prisma.enums.AgentExecutionStatus.TERMINATED,
    ],
)
def test_to_expert_run_never_reports_a_failed_run_as_completed(execution_status):
    run = experts_db._to_expert_run(
        _run_execution(executionStatus=execution_status),
        _run_workflow(),
        "unknown",
        None,
        needs_review=False,
    )
    assert run.status == execution_status.value.lower()


def test_to_expert_run_reports_a_completed_run_with_a_failed_step_as_failed():
    run = experts_db._to_expert_run(
        _run_execution(stats={"node_count": 3, "node_error_count": 1}),
        _run_workflow(),
        "unknown",
        None,
        needs_review=False,
    )
    assert run.status == "failed"


def test_to_expert_run_names_a_library_only_workflow():
    run = experts_db._to_expert_run(
        _run_execution(),
        _library_run_workflow(None, "My Private Agent"),
        "table",
        "result",
        needs_review=False,
    )
    assert run.agent_name == "My Private Agent"


def test_to_expert_run_falls_back_when_workflow_unresolved():
    run = experts_db._to_expert_run(
        _run_execution(), None, "unknown", None, needs_review=False
    )
    assert run.agent_name == "Workflow task"
    assert run.library_agent_id is None
    assert run.output_key is None
    assert run.link is None


def _output_node_exec(
    name: str,
    value,
    *,
    execution_data: dict | None = None,
    added_minutes: int = 0,
    queued_minutes: int | None = None,
    stats: dict | None = None,
    output: list | None = None,
) -> SimpleNamespace:
    base = datetime(2026, 8, 14, 9, 0, tzinfo=timezone.utc)
    return SimpleNamespace(
        stats=stats,
        executionData=execution_data,
        queuedTime=(
            base + timedelta(minutes=queued_minutes)
            if queued_minutes is not None
            else None
        ),
        addedTime=base + timedelta(minutes=added_minutes),
        Input=(
            [
                SimpleNamespace(name="name", data=name),
                SimpleNamespace(name="value", data=value),
            ]
            if execution_data is None
            else []
        ),
        Output=[SimpleNamespace(name="output", data=item) for item in output or []],
    )


def test_outputs_from_node_execs_builds_pin_map_from_input_rows():
    outputs = experts_db._outputs_from_node_execs(
        [
            _output_node_exec("status", "ok", added_minutes=0),
            _output_node_exec("results", [{"metric": "signups"}], added_minutes=1),
        ]
    )
    assert outputs == {"status": ["ok"], "results": [[{"metric": "signups"}]]}


def test_outputs_from_node_execs_prefers_execution_data_and_orders_by_time():
    outputs = experts_db._outputs_from_node_execs(
        [
            _output_node_exec(
                "", None, execution_data={"name": "rows", "value": 2}, added_minutes=5
            ),
            _output_node_exec(
                "", None, execution_data={"name": "rows", "value": 1}, added_minutes=1
            ),
        ]
    )
    assert outputs == {"rows": [1, 2]}


def test_outputs_from_node_execs_orders_queued_rows_before_unqueued_rows():
    outputs = experts_db._outputs_from_node_execs(
        [
            _output_node_exec("rows", 2, added_minutes=0, queued_minutes=5),
            _output_node_exec("rows", 1, added_minutes=1),
        ]
    )
    assert outputs == {"rows": [2, 1]}


def test_outputs_from_node_execs_skips_rows_without_name():
    outputs = experts_db._outputs_from_node_execs(
        [_output_node_exec("", None, execution_data={"other": "x"})]
    )
    assert outputs == {}


def test_outputs_from_node_execs_prefers_moderation_cleared_inputs():
    outputs = experts_db._outputs_from_node_execs(
        [
            _output_node_exec(
                "",
                None,
                execution_data={"name": "stale", "value": "stale"},
                stats={"cleared_inputs": {"name": ["report"], "value": ["cleared"]}},
            )
        ]
    )
    assert outputs == {"report": ["cleared"]}


def test_outputs_from_node_execs_uses_last_cleared_input_message():
    outputs = experts_db._outputs_from_node_execs(
        [
            _output_node_exec(
                "",
                None,
                stats={"cleared_inputs": {"name": ["rows"], "value": ["a", "b"]}},
            )
        ]
    )
    assert outputs == {"rows": ["b"]}


def test_outputs_from_node_execs_uses_yielded_output_over_input_value():
    outputs = experts_db._outputs_from_node_execs(
        [_output_node_exec("report", {"rows": 2}, output=["2 rows"])]
    )
    assert outputs == {"report": ["2 rows"]}


def test_outputs_from_node_execs_masks_moderation_cleared_outputs():
    moderated = "Failed due to content moderation"
    outputs = experts_db._outputs_from_node_execs(
        [
            _output_node_exec(
                "report",
                "raw secret",
                output=["formatted secret"],
                stats={
                    "error": moderated,
                    "cleared_inputs": {
                        "name": ["report"],
                        "value": [moderated],
                        "format": [moderated],
                    },
                    "cleared_outputs": {"output": [moderated]},
                },
            )
        ]
    )
    assert outputs == {"report": [moderated]}


def test_outputs_from_node_execs_falls_back_when_stats_are_corrupt():
    outputs = experts_db._outputs_from_node_execs(
        [_output_node_exec("status", "ok", stats={"cleared_inputs": "not-a-dict"})]
    )
    assert outputs == {"status": ["ok"]}


@pytest.mark.asyncio
async def test_list_expert_runs_scopes_queries_and_matches_pending_review():
    expert_client = SimpleNamespace(
        find_first=AsyncMock(return_value=SimpleNamespace(Workflows=[]))
    )
    execution_client = SimpleNamespace(
        find_many=AsyncMock(
            return_value=[
                _run_execution(id="exec-1"),
                _run_execution(id="exec-2", executionStatus="REVIEW"),
            ]
        )
    )
    review_client = SimpleNamespace(
        group_by=AsyncMock(return_value=[{"graphExecId": "exec-2"}])
    )

    with (
        patch.object(prisma.models.Expert, "prisma", return_value=expert_client),
        patch.object(
            prisma.models.AgentGraphExecution,
            "prisma",
            return_value=execution_client,
        ),
        patch.object(
            prisma.models.PendingHumanReview,
            "prisma",
            return_value=review_client,
        ),
        patch.object(
            experts_db,
            "_classify_run_outputs",
            new=AsyncMock(
                return_value={
                    "exec-1": ("table", "rows"),
                    "exec-2": ("unknown", None),
                }
            ),
        ),
    ):
        runs = await experts_db.list_expert_runs("owner-1", "expert-1")

    expert_where = expert_client.find_first.await_args.kwargs["where"]
    assert expert_where == {
        "id": "expert-1",
        "ownerUserId": "owner-1",
        "isTemplate": False,
        "isArchived": False,
        "ownerType": prisma.enums.OwnerType.USER,
        "visibility": prisma.enums.ResourceVisibility.PRIVATE,
    }
    execution_where = execution_client.find_many.await_args.kwargs["where"]
    assert execution_where == {
        "userId": "owner-1",
        "expertId": "expert-1",
        "isDeleted": False,
    }
    review_where = review_client.group_by.await_args.kwargs["where"]
    assert review_where["userId"] == "owner-1"
    assert set(review_where["graphExecId"]["in"]) == {"exec-1", "exec-2"}
    assert [run.status for run in runs] == ["completed", "review"]
    assert [run.needs_review for run in runs] == [False, True]


@pytest.mark.asyncio
async def test_get_expert_activity_zero_fills_the_window_on_the_owners_calendar():
    tz = "Pacific/Auckland"
    instant = datetime(2026, 1, 1, 11, 30, tzinfo=timezone.utc)
    today = instant.astimezone(ZoneInfo(tz)).date()
    yesterday = today - timedelta(days=1)
    seen: list[tuple] = []

    async def fake_query(sql: str, *args, model):
        seen.append((sql, args))
        if '"ChatSession"' in sql:
            return [model(day=today, count=2), model(day=yesterday, count=1)]
        return [model(day=today, count=3)]

    with (
        patch.object(
            experts_db, "owns_active_expert", new=AsyncMock(return_value=True)
        ),
        patch.object(
            experts_db,
            "get_user_by_id",
            new=AsyncMock(return_value=SimpleNamespace(timezone=tz)),
        ),
        patch.object(experts_db, "query_raw_with_schema", new=fake_query),
        patch.object(experts_db, "datetime", wraps=datetime) as clock,
    ):
        clock.now.return_value = instant.astimezone(ZoneInfo(tz))
        activity = await experts_db.get_expert_activity("owner-1", "expert-1")

    assert activity.timezone == tz
    assert len(activity.days) == 365
    assert activity.days[-1].day == today
    assert activity.days[0].day == today - timedelta(
        days=experts_db.EXPERT_ACTIVITY_DAYS - 1
    )
    assert [d.day for d in activity.days] == sorted(d.day for d in activity.days)
    assert (activity.days[-1].sessions, activity.days[-1].runs) == (2, 3)
    assert (activity.days[-2].sessions, activity.days[-2].runs) == (1, 0)
    assert all(d.sessions == 0 and d.runs == 0 for d in activity.days[:-2])

    assert {'"ChatSession"' in sql for sql, _ in seen} == {True, False}
    for sql, args in seen:
        assert args[:3] == ("owner-1", "expert-1", tz)
        assert args[3] == datetime.combine(
            activity.days[0].day, datetime.min.time(), tzinfo=ZoneInfo(tz)
        )
        assert ('"isDeleted" = false' in sql) == ('"AgentGraphExecution"' in sql)


@pytest.mark.asyncio
async def test_get_expert_activity_rejects_missing_or_foreign_expert():
    with (
        patch.object(
            experts_db, "owns_active_expert", new=AsyncMock(return_value=False)
        ),
        patch.object(experts_db, "query_raw_with_schema", new=AsyncMock()) as query,
        pytest.raises(experts_db.ExpertNotFoundError),
    ):
        await experts_db.get_expert_activity("owner-1", "foreign-expert")

    query.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_get_expert_activity_counts_sessions_by_day(server: SpinTestServer):
    owner = await _create_seed_user()
    raised = await experts_db.create_raised_expert(
        owner.id, name="Otto", role=None, voice_preferences=None
    )
    for _ in range(2):
        await create_chat_session(owner.id, dry_run=False, expert_id=raised.expert.id)
    await create_chat_session(owner.id, dry_run=False)

    instant = datetime(2026, 1, 1, 23, 59, tzinfo=timezone.utc)
    await prisma.models.ChatSession.prisma().update_many(
        where={"userId": owner.id}, data={"createdAt": instant}
    )
    with patch.object(experts_db, "datetime", wraps=datetime) as clock:
        clock.now.return_value = instant
        activity = await experts_db.get_expert_activity(owner.id, raised.expert.id)

    assert activity.timezone == "UTC"
    assert activity.days[-1].day == instant.date()
    assert activity.days[-1].sessions == 2
    assert sum(d.sessions for d in activity.days) == 2
    assert sum(d.runs for d in activity.days) == 0


@pytest.mark.asyncio
async def test_list_expert_runs_rejects_missing_or_foreign_expert():
    expert_client = SimpleNamespace(find_first=AsyncMock(return_value=None))

    with (
        patch.object(
            prisma.models.Expert,
            "prisma",
            return_value=expert_client,
        ),
        pytest.raises(experts_db.ExpertNotFoundError),
    ):
        await experts_db.list_expert_runs("owner-1", "foreign-expert")

    assert expert_client.find_first.await_args.kwargs["where"]["ownerUserId"] == (
        "owner-1"
    )


@pytest.mark.asyncio
async def test_classify_run_outputs_degrades_only_corrupt_execution():
    node_client = SimpleNamespace(
        find_many=AsyncMock(
            return_value=[
                SimpleNamespace(
                    agentGraphExecutionId="exec-bad",
                    **vars(_output_node_exec("broken", {"bad": True})),
                ),
                SimpleNamespace(
                    agentGraphExecutionId="exec-good",
                    **vars(_output_node_exec("report", "word " * 100)),
                ),
            ]
        )
    )

    with (
        patch.object(
            prisma.models.AgentNodeExecution,
            "prisma",
            return_value=node_client,
        ),
        patch.object(
            experts_db,
            "classify_run_output",
            side_effect=[ValueError("corrupt output"), ("doc", "report")],
        ),
    ):
        classified = await experts_db._classify_run_outputs(["exec-bad", "exec-good"])

    assert classified == {
        "exec-bad": ("unknown", None),
        "exec-good": ("doc", "report"),
    }


@pytest.mark.asyncio
async def test_classify_run_outputs_reads_what_the_output_node_yielded():
    """A formatted output is classified as the text it rendered, so the query
    must load the Output rows: Prisma returns only the relations it includes."""

    async def find_many(*, where, include):
        node_exec = _output_node_exec("report", {"rows": 2}, output=["word " * 100])
        if not include.get("Output"):
            node_exec.Output = None
        return [SimpleNamespace(agentGraphExecutionId="exec-1", **vars(node_exec))]

    with patch.object(
        prisma.models.AgentNodeExecution,
        "prisma",
        return_value=SimpleNamespace(find_many=find_many),
    ):
        classified = await experts_db._classify_run_outputs(["exec-1"])

    assert classified == {"exec-1": ("doc", "report")}


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_fields_patches_subset_only(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    updated = await experts_db.update_soul_fields(
        test_user.id,
        hired.expert.id,
        voice_preferences="Warm and concise.",
    )

    assert updated.voice_preferences == "Warm and concise."
    # Untouched fields (including the name) are preserved.
    assert updated.identity == hired.expert.identity
    assert updated.name == hired.expert.name
    assert updated.boundaries == hired.expert.boundaries


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_fields_scopes_by_owner(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.update_soul_fields(
            other_user.id, hired.expert.id, identity="Hijacked identity."
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_fields_concurrent_disjoint_edits_both_persist(
    server: SpinTestServer, test_user
):
    """Each call writes only its own column, so neither edit is clobbered."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    await asyncio.gather(
        experts_db.update_soul_fields(
            test_user.id, hired.expert.id, voice_preferences="Warm and concise."
        ),
        experts_db.update_soul_fields(
            test_user.id, hired.expert.id, boundaries="Never email externally."
        ),
    )

    fetched = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert fetched is not None
    assert fetched.voice_preferences == "Warm and concise."
    assert fetched.boundaries == "Never email externally."


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_fields_rejects_empty_patch():
    with pytest.raises(ValueError, match="At least one Soul field"):
        await experts_db.update_soul_fields("user-1", "expert-1")


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_fields_if_current_requires_expected_value():
    with pytest.raises(ValueError, match="Expected value required"):
        await experts_db.update_soul_fields_if_current(
            "user-1", "expert-1", identity="New identity."
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_fields_if_current_is_atomic(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    before = hired.expert.voice_preferences

    applied = await experts_db.update_soul_fields_if_current(
        test_user.id,
        hired.expert.id,
        voice_preferences="Warm and concise.",
        expected_voice_preferences=before,
    )
    stale_apply = await experts_db.update_soul_fields_if_current(
        test_user.id,
        hired.expert.id,
        voice_preferences="Stale overwrite.",
        expected_voice_preferences=before,
    )

    fetched = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert applied is True
    assert stale_apply is False
    assert fetched is not None
    assert fetched.voice_preferences == "Warm and concise."


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_fields_if_current_sent_again_answers_applied(
    server: SpinTestServer, test_user
):
    """A resend of the edit, made when its client lost the first send's
    answer, finds the field moved by that first send to what it sends: the
    same success, not "someone else changed it", and no second
    writing-style event. One sending something else is refused."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    before = hired.expert.voice_preferences

    def send(voice: str):
        return experts_db.update_soul_fields_if_current(
            test_user.id,
            hired.expert.id,
            voice_preferences=voice,
            expected_voice_preferences=before,
        )

    with patch.object(experts_db, "_emit_writing_style_added") as emitted:
        first = await send("Warm and concise.")
        resent = await send("Warm and concise.")
        other = await send("Something else.")

    assert (first, resent, other) == (True, True, False)
    emitted.assert_called_once_with(
        test_user.id, hired.expert.id, before, "Warm and concise."
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_two_sends_of_one_soul_field_edit_at_once_both_answer_applied(
    server: SpinTestServer, test_user
):
    """Both sends find the original field and wait to change it, behind the
    expert's row held here: the first changes it, and the second, its
    compare-and-set now matching nothing, finds the field already what it
    sends, and answers applied too."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    before = hired.expert.voice_preferences

    def send():
        return experts_db.update_soul_fields_if_current(
            test_user.id,
            hired.expert.id,
            voice_preferences="Warm and concise.",
            expected_voice_preferences=before,
        )

    async with row_held("Expert", hired.expert.id) as held:
        sends = asyncio.gather(send(), send())
        try:
            await held.let_go(2)
        finally:
            answers = await sends

    fetched = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert (answers, fetched and fetched.voice_preferences) == (
        [True, True],
        "Warm and concise.",
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_if_current_sent_again_answers_with_the_soul(
    server: SpinTestServer, test_user
):
    """A resend of the whole-soul edit finds the soul its first send wrote,
    and answers with the expert as that send did. An edit from the same
    preview to another soul is refused."""
    expert_id = await _expert_with_known_soul(test_user.id)

    first = await _apply_next_soul(test_user.id, expert_id)
    resent = await _apply_next_soul(test_user.id, expert_id)
    other = await experts_db.update_soul_if_current(
        test_user.id,
        expert_id,
        _NEXT_SOUL.model_copy(update={"identity": "You are someone else."}),
        expected_name=_CURRENT_SOUL.name,
        expected_identity=_CURRENT_SOUL.identity,
        expected_voice_preferences=_CURRENT_SOUL.voice_preferences,
        expected_boundaries=_CURRENT_SOUL.boundaries,
    )

    assert [
        expert and (expert.name, expert.identity) for expert in (first, resent, other)
    ] == [(_NEXT_SOUL.name, _NEXT_SOUL.identity)] * 2 + [None]


@pytest.mark.asyncio(loop_scope="session")
async def test_two_sends_of_one_soul_edit_at_once_both_answer_with_the_soul(
    server: SpinTestServer, test_user
):
    """Both sends find the original soul and wait to change it, behind the
    expert's row held here: the first writes the new soul, and the second,
    its compare-and-set now matching nothing, finds the soul already what it
    sends, and answers with the expert too."""
    expert_id = await _expert_with_known_soul(test_user.id)

    async with row_held("Expert", expert_id) as held:
        sends = asyncio.gather(
            _apply_next_soul(test_user.id, expert_id),
            _apply_next_soul(test_user.id, expert_id),
        )
        try:
            await held.let_go(2)
        finally:
            answers = await sends

    assert [expert and (expert.name, expert.identity) for expert in answers] == [
        (_NEXT_SOUL.name, _NEXT_SOUL.identity)
    ] * 2


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_fields_if_current_scopes_by_owner(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    applied = await experts_db.update_soul_fields_if_current(
        other_user.id,
        hired.expert.id,
        identity="Hijacked identity.",
        expected_identity=hired.expert.identity,
    )

    fetched = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert applied is False
    assert fetched is not None
    assert fetched.identity == hired.expert.identity


def test_expert_soul_fields_patch_rejects_blank_identity():
    with pytest.raises(pydantic.ValidationError):
        ExpertSoulFieldsPatch(identity="   ")


def test_expert_soul_fields_patch_enforces_length_caps():
    with pytest.raises(pydantic.ValidationError):
        ExpertSoulFieldsPatch(identity="x" * 10_001)
    with pytest.raises(pydantic.ValidationError):
        ExpertSoulFieldsPatch(voice_preferences="x" * 4_001)
    with pytest.raises(pydantic.ValidationError):
        ExpertSoulFieldsPatch(boundaries="x" * 4_001)


def test_expert_soul_fields_patch_strips_and_preserves_none():
    patch = ExpertSoulFieldsPatch(
        voice_preferences="   ", boundaries="  Keep it short.  "
    )
    assert patch.voice_preferences == ""
    assert patch.boundaries == "Keep it short."
    assert patch.identity is None


@pytest.mark.asyncio(loop_scope="session")
async def test_update_skills_resolves_every_name_before_copying(
    server: SpinTestServer, test_user, monkeypatch
):
    copies: list[str] = []

    async def _find(user_id, names, organization_id=None):
        return {n.strip().lower(): n for n in names if n != "missing"}

    async def _copy(user_id, expert_id, name):
        copies.append(name)
        return name

    monkeypatch.setattr(experts_db, "find_user_skill_slugs", _find)
    monkeypatch.setattr(experts_db, "copy_skill_to_expert", _copy)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(NotFoundError):
        await experts_db.update_skills(
            test_user.id, hired.expert.id, ["valid", "missing"]
        )
    assert copies == []


@pytest.mark.asyncio(loop_scope="session")
async def test_update_skills_rejects_attach_and_remove_before_copying(
    server: SpinTestServer, test_user, monkeypatch
):
    copies: list[str] = []

    async def _find(user_id, names, organization_id=None):
        return {n.strip().lower(): n for n in names}

    async def _copy(user_id, expert_id, name):
        copies.append(name)
        return name

    async def _listing_name(listing_id):
        return "Deep Research"

    monkeypatch.setattr(experts_db, "find_user_skill_slugs", _find)
    monkeypatch.setattr(experts_db, "copy_skill_to_expert", _copy)
    monkeypatch.setattr(experts_db, "_resolve_marketplace_skill_name", _listing_name)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(ValueError, match="both attached and removed"):
        await experts_db.update_skills(
            test_user.id,
            hired.expert.id,
            ["valid"],
            marketplace_listing_ids=["listing-1"],
            remove=["deep_research"],
        )
    assert copies == []


@pytest.mark.asyncio(loop_scope="session")
async def test_update_skills_keeps_the_display_name_of_a_skill_already_carried(
    server: SpinTestServer, test_user, monkeypatch
):
    """Copying returns the folder slug; a name the expert already carries must
    not be renamed to it behind the user's back."""
    monkeypatch.setattr(experts_db, "find_user_skill_slugs", _slugs("deep-research"))
    monkeypatch.setattr(experts_db, "copy_skill_to_expert", _copied_slug)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.add_expert_skill_name(
        test_user.id, hired.expert.id, "Deep Research"
    )

    updated = await experts_db.update_skills(
        test_user.id, hired.expert.id, ["Deep Research"]
    )

    assert updated.skills == ["Deep Research"]


async def _copied_slug(user_id, expert_id, name):
    return name.strip().lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_update_skills_drops_a_name_whose_source_vanished_before_the_copy(
    server: SpinTestServer, test_user, monkeypatch
):
    """The library lookup and the copy are separate awaits, so a skill can be
    deleted in between; the row must not end up listing it."""

    async def _find(user_id, names, organization_id=None):
        return {n.strip().lower(): n for n in names}

    async def _copy(user_id, expert_id, name):
        return None if name == "vanishing" else name

    monkeypatch.setattr(experts_db, "find_user_skill_slugs", _find)
    monkeypatch.setattr(experts_db, "copy_skill_to_expert", _copy)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    updated = await experts_db.update_skills(
        test_user.id, hired.expert.id, ["kept", "vanishing"]
    )

    assert updated.skills == ["kept"]


@pytest.mark.asyncio(loop_scope="session")
async def test_expert_skill_names_add_and_remove_atomically(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    expert_id = hired.expert.id

    await asyncio.gather(
        experts_db.add_expert_skill_name(test_user.id, expert_id, "alpha"),
        experts_db.add_expert_skill_name(test_user.id, expert_id, "beta"),
        experts_db.add_expert_skill_name(test_user.id, expert_id, "Alpha"),
    )
    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    assert row is not None
    assert sorted(s.lower() for s in row.skills) == sorted(
        {*(s.lower() for s in template.skills), "alpha", "beta"}
    )

    await experts_db.remove_expert_skill_name(test_user.id, expert_id, "ALPHA")
    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    assert row is not None
    assert "alpha" not in {s.lower() for s in row.skills}

    await experts_db.add_expert_skill_names(
        test_user.id, expert_id, ["gamma", "Beta", "Gamma", "delta"]
    )
    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    assert row is not None
    assert [s for s in row.skills if s.lower() in {"beta", "gamma", "delta"}] == [
        "beta",
        "gamma",
        "delta",
    ]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("operation", ["add", "remove"])
async def test_expert_skill_name_write_keeps_an_append_that_lands_mid_write(
    server: SpinTestServer, test_user, operation
):
    """store_skill can append to the row between this write's read and its
    update; the update must retry against the new list, never overwrite it."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    expert_id = hired.expert.id
    await experts_db.add_expert_skill_name(test_user.id, expert_id, "stale")
    real = prisma.models.Expert.prisma()
    raced: list[bool] = []

    async def read_then_race(**kwargs):
        row = await real.find_first(**kwargs)
        if not raced:
            raced.append(True)
            await real.update(
                where={"id": expert_id}, data={"skills": {"push": ["from-the-chat"]}}
            )
        return row

    manager = SimpleNamespace(find_first=read_then_race, update_many=real.update_many)
    with patch.object(prisma.models.Expert, "prisma", return_value=manager):
        if operation == "add":
            await experts_db.add_expert_skill_name(
                test_user.id, expert_id, "from-the-ui"
            )
        else:
            await experts_db.remove_expert_skill_name(test_user.id, expert_id, "stale")

    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    assert row is not None and raced
    names = {s.lower() for s in row.skills}
    assert "from-the-chat" in names
    if operation == "add":
        assert "from-the-ui" in names
    else:
        assert "stale" not in names


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("name", ["old-skill", "agent_building_guide"])
async def test_update_skills_dropping_a_skill_removes_the_copy_and_the_row_name(
    server: SpinTestServer, test_user, name
):
    """A dropped skill loses its folder copy, or the listing, which reads the
    folder, would keep offering it; a built-in has no copy, so only the row
    write in update_skills removes its name."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    expert_id = hired.expert.id
    fake = _FakeWorkspaceManager()
    copy = f"/experts/{expert_id}/skills/{name}/SKILL.md"
    if name == "old-skill":
        fake.files[copy] = b"---\nname: old-skill\ndescription: d\n---\nsteps\n"
    await experts_db.add_expert_skill_name(test_user.id, expert_id, name)

    with patch(
        "backend.copilot.tools.skills._get_user_skill_manager",
        new=AsyncMock(return_value=fake),
    ):
        updated = await experts_db.update_skills(
            test_user.id, expert_id, [], remove=[name]
        )

    assert copy not in fake.files
    assert name not in {s.lower() for s in updated.skills}


@pytest.mark.asyncio(loop_scope="session")
async def test_update_skills_from_a_stale_list_keeps_a_skill_the_client_never_saw(
    server: SpinTestServer, test_user, monkeypatch
):
    """SECRT-2693: the expert distils a skill after the client read its list;
    saving that stale list must not delete the new skill, and only a name the
    client asks to remove is removed."""
    monkeypatch.setattr(experts_db, "find_user_skill_slugs", _no_library_skills)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    expert_id = hired.expert.id
    await experts_db.add_expert_skill_name(test_user.id, expert_id, "kept")
    fake = _FakeWorkspaceManager()
    fresh = f"/experts/{expert_id}/skills/fresh-skill/SKILL.md"
    fake.files[fresh] = b"---\nname: fresh-skill\ndescription: d\n---\nsteps\n"
    kept = f"/experts/{expert_id}/skills/kept/SKILL.md"
    fake.files[kept] = b"---\nname: kept\ndescription: d\n---\nsteps\n"
    await experts_db.add_expert_skill_name(test_user.id, expert_id, "fresh-skill")

    with patch(
        "backend.copilot.tools.skills._get_user_skill_manager",
        new=AsyncMock(return_value=fake),
    ):
        stale = await experts_db.update_skills(test_user.id, expert_id, ["kept"])
        assert fresh in fake.files
        assert {"kept", "fresh-skill"} <= {s.lower() for s in stale.skills}

        removed = await experts_db.update_skills(
            test_user.id, expert_id, [], remove=["kept"]
        )

    assert kept not in fake.files
    assert fresh in fake.files
    names = {s.lower() for s in removed.skills}
    assert "kept" not in names
    assert "fresh-skill" in names


@pytest.mark.asyncio(loop_scope="session")
async def test_update_skills_attaching_a_marketplace_skill_reaches_the_cached_index(
    server: SpinTestServer, test_user, monkeypatch
):
    """The expert's skill index is cached for minutes. A marketplace name lands
    on the row alone, and the next rebuild heals the user's own copy into the
    expert's folder, so the attach has to drop the cached index or the expert
    would not see the skill until the entry expired."""

    async def _listing_name(_listing_id):
        return "deep-research"

    monkeypatch.setattr(experts_db, "_resolve_marketplace_skill_name", _listing_name)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    expert_id = hired.expert.id
    fake = _FakeWorkspaceManager()
    fake.files["/skills/deep-research/SKILL.md"] = (
        b"---\nname: deep-research\ndescription: d\n---\nsteps\n"
    )

    with patch(
        "backend.copilot.tools.skills._get_user_skill_manager",
        new=AsyncMock(return_value=fake),
    ):
        assert await list_user_skills(test_user.id, expert_id) == []
        await experts_db.update_skills(
            test_user.id, expert_id, [], marketplace_listing_ids=["listing-1"]
        )
        listed = await list_user_skills(test_user.id, expert_id)

    assert [s.name for s in listed] == ["deep-research"]


@pytest.mark.asyncio(loop_scope="session")
async def test_update_skills_failing_part_way_still_drops_the_cached_index(
    server: SpinTestServer, test_user, monkeypatch
):
    """A name written before the failure stays on the row, so the cached index
    must not keep showing the list from before it for minutes."""
    names = {"listing-1": "deep-research", "listing-2": "web-research"}
    real_add = experts_db.add_expert_skill_name
    added: list[str] = []

    async def _listing_name(listing_id):
        return names[listing_id]

    async def _add_one_then_fail(user_id, expert_id, name):
        if added:
            raise RuntimeError("the database went away")
        added.append(name)
        await real_add(user_id, expert_id, name)

    monkeypatch.setattr(experts_db, "_resolve_marketplace_skill_name", _listing_name)
    monkeypatch.setattr(experts_db, "add_expert_skill_name", _add_one_then_fail)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    expert_id = hired.expert.id
    fake = _FakeWorkspaceManager()
    fake.files["/skills/deep-research/SKILL.md"] = (
        b"---\nname: deep-research\ndescription: d\n---\nsteps\n"
    )

    with patch(
        "backend.copilot.tools.skills._get_user_skill_manager",
        new=AsyncMock(return_value=fake),
    ):
        assert await list_user_skills(test_user.id, expert_id) == []
        with pytest.raises(RuntimeError):
            await experts_db.update_skills(
                test_user.id,
                expert_id,
                [],
                marketplace_listing_ids=["listing-1", "listing-2"],
            )
        listed = await list_user_skills(test_user.id, expert_id)

    assert added == ["deep-research"]
    assert [s.name for s in listed] == ["deep-research"]


async def _no_library_skills(_user_id, _names, organization_id=None):
    return {}


@pytest.mark.asyncio(loop_scope="session")
async def test_expert_skill_names_treat_a_display_name_and_its_slug_as_one(
    server: SpinTestServer, test_user
):
    """The row can hold a display name ("My Skill") for the skill stored as
    "my-skill": recording the slug adds no second entry, and forgetting either
    spelling removes the one entry."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    expert_id = hired.expert.id

    await experts_db.add_expert_skill_name(test_user.id, expert_id, "My Skill")
    await experts_db.add_expert_skill_name(test_user.id, expert_id, "my-skill")
    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    assert row is not None
    assert [s for s in row.skills if s.lower() in ("my skill", "my-skill")] == [
        "My Skill"
    ]

    await experts_db.remove_expert_skill_name(test_user.id, expert_id, "my-skill")
    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    assert row is not None
    assert not [s for s in row.skills if s.lower() in ("my skill", "my-skill")]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("operation", ["add", "remove"])
async def test_expert_skill_name_write_gives_up_as_a_conflict_after_losing_every_race(
    server: SpinTestServer, test_user, operation
):
    """A row that keeps changing under the write ends in the typed conflict the
    API maps to 409, after a bounded number of attempts and with nothing written."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    expert_id = hired.expert.id
    await experts_db.add_expert_skill_name(test_user.id, expert_id, "stale")
    before = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    assert before is not None
    real = prisma.models.Expert.prisma()
    attempts: list[int] = []

    async def always_loses(**kwargs):
        attempts.append(1)
        return 0

    manager = SimpleNamespace(find_first=real.find_first, update_many=always_loses)
    with patch.object(prisma.models.Expert, "prisma", return_value=manager):
        with pytest.raises(ConflictError):
            if operation == "add":
                await experts_db.add_expert_skill_name(
                    test_user.id, expert_id, "new-name"
                )
            else:
                await experts_db.remove_expert_skill_name(
                    test_user.id, expert_id, "stale"
                )

    assert len(attempts) == experts_db._SKILL_NAME_WRITE_ATTEMPTS
    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    assert row is not None and row.skills == before.skills


async def _template(name: str, **fields) -> prisma.models.Expert:
    template = await prisma.models.Expert.prisma().create(
        data={
            "name": name,
            "role": fields.pop("role", "Writer"),
            "identity": f"You are {name}.",
            "isTemplate": True,
            **fields,
        }
    )
    _seeded_template_ids.append(template.id)
    return template


@pytest.mark.asyncio(loop_scope="session")
async def test_get_template_reads_one_live_template_and_nothing_else(
    server: SpinTestServer, test_user
):
    """The gate names a held hire's template inside a 1 s budget, so it reads
    that one row; a retired template or a hired expert is not a template."""
    suffix = uuid.uuid4().hex[:8]
    live = await _template(f"Ada {suffix}")
    retired = await _template(f"Old {suffix}", isArchived=True)
    hired = await experts_db.hire_expert(test_user.id, live.id, None)

    found = await experts_db.get_template(live.id)
    assert found is not None and found.name == live.name and found.is_template
    assert await experts_db.get_template(retired.id) is None
    assert await experts_db.get_template(hired.expert.id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_hidden_templates_reach_only_staff_and_their_cohort(
    server: SpinTestServer, test_user
):
    """A draft and a flagged template are off the roster, unreadable and
    unhirable until the user has the flag, and never shown signed out. The
    hire carries neither column, so it keeps working once they are hidden."""
    suffix = uuid.uuid4().hex[:8]
    draft = await _template(f"Dana {suffix}", isDraft=True)
    cohort = await _template(f"Cora {suffix}", accessFlag=f"beta-{suffix}")
    hidden = {draft.id, cohort.id}
    on: set[str] = set()

    async def roster(user_id: str | None) -> dict[str, Expert]:
        return {t.id: t for t in await experts_db.list_templates(user_id=user_id)}

    with patch.object(
        visibility,
        "is_flag_key_enabled",
        AsyncMock(side_effect=lambda key, user_id: key in on),
    ):
        assert hidden.isdisjoint(await roster(test_user.id))
        assert await experts_db.get_template(draft.id, test_user.id) is None
        with pytest.raises(experts_db.ExpertTemplateNotFoundError):
            await experts_db.hire_expert(test_user.id, draft.id, None)

        on.update({Flag.EXPERT_DRAFTS.value, f"beta-{suffix}"})
        listed = await roster(test_user.id)
        assert hidden <= listed.keys() and listed[draft.id].is_draft
        assert hidden.isdisjoint(await roster(None))
        hired = await experts_db.hire_expert(test_user.id, draft.id, None)

        on.clear()
        expert = await experts_db.get_expert(test_user.id, hired.expert.id)
    row = await prisma.models.Expert.prisma().find_unique(where={"id": hired.expert.id})
    assert expert is not None and not expert.is_draft
    assert row is not None and not row.isDraft and row.accessFlag is None


@pytest.mark.asyncio(loop_scope="session")
async def test_a_hire_of_a_hidden_template_can_still_retry_its_setup(
    server: SpinTestServer, test_user, monkeypatch
):
    """Losing the flag closes a template to new hires, not to a hire the user
    already holds: re-hiring starts its failed setup again. An archived hire
    of it is not revived."""
    suffix = uuid.uuid4().hex[:8]
    draft = await _template(f"Dana {suffix}", isDraft=True)
    on = {Flag.EXPERT_DRAFTS.value}
    spawn = MagicMock(side_effect=lambda coro, name: coro.close())
    monkeypatch.setattr(experts_db, "spawn_background_task", spawn)

    with patch.object(
        visibility,
        "is_flag_key_enabled",
        AsyncMock(side_effect=lambda key, user_id: key in on),
    ):
        hired = await experts_db.hire_expert(test_user.id, draft.id, None)
        await prisma.models.Expert.prisma().update(
            where={"id": hired.expert.id},
            data={"setupStatus": prisma.enums.ExpertSetupStatus.FAILED},
        )
        on.clear()
        spawn.reset_mock()

        # Otto's hire tool finds it the same way, though the roster hides it.
        assert await experts_db.get_template(draft.id, test_user.id) is None
        held = await experts_db.get_held_template(draft.id, test_user.id)
        assert held is not None and held.id == draft.id

        # Kills: checking the template's visibility before the user's own hire.
        retried = await experts_db.hire_expert(test_user.id, draft.id, None)
        assert retried.expert.id == hired.expert.id
        assert [c.kwargs["name"] for c in spawn.call_args_list] == [
            f"hire-setup-{hired.expert.id}"
        ]

        await prisma.models.Expert.prisma().update(
            where={"id": hired.expert.id}, data={"isArchived": True}
        )
        # Kills: a hidden template reviving an archived hire.
        with pytest.raises(experts_db.ExpertTemplateNotFoundError):
            await experts_db.hire_expert(test_user.id, draft.id, None)
        assert await experts_db.get_held_template(draft.id, test_user.id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_list_templates_filters_by_category(server: SpinTestServer):
    """A category chip narrows the roster, and never widens it: an expert
    filed under another category must not surface under an unrelated chip."""
    suffix = uuid.uuid4().hex[:8]
    marketer = await _template(f"Mira {suffix}", categories=["marketing"])
    seller = await _template(f"Sal {suffix}", categories=["sales"])

    listed = {t.id for t in await experts_db.list_templates(category="marketing")}
    assert marketer.id in listed
    assert seller.id not in listed

    assert marketer.categories == ["marketing"]


@pytest.mark.asyncio(loop_scope="session")
async def test_list_templates_search_matches_underscores_literally(
    server: SpinTestServer,
):
    """A roster search is a literal substring match: `_` is the character,
    not a one-character wildcard (#15660)."""
    suffix = uuid.uuid4().hex[:8]
    named = await _template(f"first_last {suffix}")
    lookalike = await _template(f"firstxlast {suffix}")

    found = await experts_db.list_templates(search_query=f"first_last {suffix}")

    listed = {t.id for t in found}
    assert named.id in listed
    assert lookalike.id not in listed


@pytest.mark.asyncio(loop_scope="session")
async def test_list_templates_category_filter_accepts_a_legacy_alias(
    server: SpinTestServer,
):
    """`category_match_values` folds aliases, so a chip stored as "seo"
    still matches an expert filed under the canonical "marketing"."""
    suffix = uuid.uuid4().hex[:8]
    marketer = await _template(f"Mo {suffix}", categories=["marketing"])
    seller = await _template(f"So {suffix}", categories=["sales"])

    listed = {t.id for t in await experts_db.list_templates(category="seo")}
    assert marketer.id in listed
    # Without the exclusion this passes on an unfiltered list, which would
    # prove nothing about the alias.
    assert seller.id not in listed


@pytest.mark.asyncio(loop_scope="session")
async def test_list_templates_without_a_category_keeps_uncategorised_experts(
    server: SpinTestServer,
):
    """The unfiltered roster is the whole roster. `category_filter_values`
    would narrow it to experts that HAVE a canonical category once
    `marketplace_require_canonical_category` is on, hiding this one."""
    plain = await _template(f"Nil {uuid.uuid4().hex[:8]}")

    assert plain.categories == []
    assert plain.id in {t.id for t in await experts_db.list_templates()}


@pytest.mark.asyncio(loop_scope="session")
async def test_list_templates_searches_name_role_job_title_tagline_and_bio(
    server: SpinTestServer,
):
    suffix = uuid.uuid4().hex[:8]
    by_name = await _template(f"Marigold {suffix}")
    by_role = await _template(f"Roleful {suffix}", role=f"Podcaster {suffix}")
    by_job_title = await _template(
        f"Titled {suffix}", jobTitle=f"Social Media Manager {suffix}"
    )
    by_tagline = await _template(f"Tagged {suffix}", tagline=f"Books {suffix} tours")
    by_bio = await _template(f"Biod {suffix}", bio=f"Fifteen years of {suffix} work")

    async def ids_for(query: str) -> set[str]:
        return {t.id for t in await experts_db.list_templates(search_query=query)}

    assert by_name.id in await ids_for("marigold")
    assert by_role.id in await ids_for(f"podcaster {suffix}")
    # The title line the card shows ("Jules · Social Media Manager").
    assert by_job_title.id in await ids_for("social media")
    assert by_tagline.id in await ids_for(f"books {suffix}")
    assert by_bio.id in await ids_for(f"fifteen years of {suffix}")

    # One term, five templates: the OR spans the five searchable columns.
    assert await ids_for(suffix) >= {
        by_name.id,
        by_role.id,
        by_job_title.id,
        by_tagline.id,
        by_bio.id,
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_list_templates_search_misses_return_nothing(server: SpinTestServer):
    await _template(f"Quiet {uuid.uuid4().hex[:8]}")

    assert await experts_db.list_templates(search_query=uuid.uuid4().hex) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_list_templates_treats_a_blank_search_as_no_filter(
    server: SpinTestServer,
):
    template = await _template(f"Blank {uuid.uuid4().hex[:8]}")

    listed = await experts_db.list_templates(search_query="   ")

    assert template.id in {t.id for t in listed}


@pytest.mark.asyncio(loop_scope="session")
async def test_list_templates_combines_search_and_category(server: SpinTestServer):
    suffix = uuid.uuid4().hex[:8]
    matching = await _template(f"Both {suffix}", categories=["marketing"])
    wrong_category = await _template(f"Both {suffix} too", categories=["sales"])
    # Right category, wrong name: without the search half this one leaks in,
    # which is what makes the test load-bearing for both filters at once.
    wrong_name = await _template(f"Neither {suffix}", categories=["marketing"])

    listed = {
        t.id
        for t in await experts_db.list_templates(
            search_query=f"both {suffix}", category="marketing"
        )
    }
    assert listed == {matching.id}
    assert wrong_category.id not in listed
    assert wrong_name.id not in listed


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_copies_the_template_categories(server: SpinTestServer, test_user):
    template = await _template(f"Cat {uuid.uuid4().hex[:8]}", categories=["operations"])

    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    assert hired.expert.categories == ["operations"]


@pytest.mark.asyncio(loop_scope="session")
async def test_seed_roster_files_every_template_under_a_canonical_category(
    server: SpinTestServer, fixture_roster: dict[str, seed.RosterEntry]
):
    await _load_roster_store_assets()
    await seed.seed_roster(list(fixture_roster.values()))
    ids = await _seeded_template_ids_of(fixture_roster)
    # The seed writes drafts too, and list_templates hides them.
    seeded = {t.name: t for t in await experts_db.list_all_templates() if t.id in ids}

    for entry in fixture_roster.values():
        assert seeded[entry["name"]].categories == entry["categories"]
        assert set(entry["categories"]) <= {c.value for c in StoreCategory}


# =============================================================================
# Funnel analytics emissions
# =============================================================================


def _expert_hired(result, template_id: str, **extra) -> dict:
    return {
        "expert_id": result.expert.id,
        "template_id": template_id,
        "name": result.expert.name,
        "failed_preloads_count": 0,
        **extra,
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_expert_emits_expert_hired(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    with patch.object(experts_db, "emit_funnel_event") as emit:
        result = await experts_db.hire_expert(test_user.id, template.id, None)
    emit.assert_called_once_with(
        test_user.id, "expert_hired", _expert_hired(result, template.id)
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_expert_hired_carries_the_hiring_surface(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    with patch.object(experts_db, "emit_funnel_event") as emit:
        result = await experts_db.hire_expert(
            test_user.id, template.id, None, "onboarding"
        )
    emit.assert_called_once_with(
        test_user.id,
        "expert_hired",
        _expert_hired(result, template.id, surface="onboarding"),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_expert_hired_says_the_plan_made_a_fresh_or_a_revived_hire(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    with patch.object(experts_db, "emit_funnel_event") as emit:
        hired = await experts_db.hire_expert(
            test_user.id, template.id, None, "onboarding", via="plan"
        )
    emit.assert_called_once_with(
        test_user.id,
        "expert_hired",
        _expert_hired(hired, template.id, surface="onboarding", via="plan"),
    )

    await experts_db.archive_expert(test_user.id, hired.expert.id)
    with patch.object(experts_db, "emit_funnel_event") as emit:
        revived = await experts_db.hire_expert(
            test_user.id, template.id, None, "onboarding", via="plan"
        )

    assert revived.expert.id == hired.expert.id
    emit.assert_called_once_with(
        test_user.id,
        "expert_hired",
        _expert_hired(revived, template.id, surface="onboarding", via="plan"),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_expert_hired_names_no_via_when_a_person_rehires_a_plan_hire(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(
        test_user.id, template.id, None, "onboarding", via="plan"
    )
    await experts_db.archive_expert(test_user.id, hired.expert.id)

    with patch.object(experts_db, "emit_funnel_event") as emit:
        revived = await experts_db.hire_expert(
            test_user.id, template.id, None, "expert_page"
        )

    assert revived.expert.id == hired.expert.id
    emit.assert_called_once_with(
        test_user.id,
        "expert_hired",
        _expert_hired(revived, template.id, surface="expert_page"),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_expert_emits_hire_failed_on_unknown_template(
    server: SpinTestServer, test_user
):
    with patch.object(experts_db, "emit_funnel_event") as emit:
        with pytest.raises(experts_db.ExpertTemplateNotFoundError):
            await experts_db.hire_expert(test_user.id, "missing-template-id", None)
    emit.assert_called_once_with(
        test_user.id,
        "hire_failed",
        {"template_id": "missing-template-id", "failed_preloads_count": 0},
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_expert_hired_reports_failed_preloads_count(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    with patch.object(
        experts_db.library_db,
        "add_store_agent_to_library",
        new_callable=AsyncMock,
        side_effect=RuntimeError("install exploded"),
    ):
        with patch.object(experts_db, "emit_funnel_event") as emit:
            result = await experts_db.hire_expert(test_user.id, template.id, None)
    emit.assert_called_once_with(
        test_user.id,
        "expert_hired",
        _expert_hired(result, template.id, failed_preloads_count=1),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_raising_retry_keeps_the_failures_an_earlier_attempt_named(
    server: SpinTestServer, test_user, monkeypatch
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    monkeypatch.setattr(
        experts_db,
        "_install_hire_contents",
        AsyncMock(
            side_effect=[
                (["Agent X"], ["skill-a"]),
                RuntimeError("db"),
                RuntimeError("db"),
            ]
        ),
    )

    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db._run_hire_setup(
            test_user.id, hired.expert.id, template.id, count_hire=True
        )

    # Kills: resetting the failures when a later attempt raises.
    done = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert done is not None
    assert done.setup_status == "failed"
    assert done.setup_failures == ["Agent X", "skill-a"]
    emit.assert_called_once_with(
        test_user.id,
        "expert_hired",
        _expert_hired(hired, template.id, failed_preloads_count=1),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_setup_that_only_raised_reports_the_preloads_it_lacks(
    server: SpinTestServer, test_user, monkeypatch
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    with patch.object(
        experts_db.library_db,
        "add_store_agent_to_library",
        new_callable=AsyncMock,
        side_effect=RuntimeError("install exploded"),
    ):
        hired = await experts_db.hire_expert(test_user.id, template.id, None)
    named = hired.expert.setup_failures
    assert len(named) == 1
    monkeypatch.setattr(
        experts_db, "_install_hire_contents", AsyncMock(side_effect=RuntimeError("db"))
    )

    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db._run_hire_setup(
            test_user.id, hired.expert.id, template.id, count_hire=True
        )

    # Kills: settling a total failure with no failures and a zero count.
    done = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert done is not None
    assert done.setup_status == "failed"
    assert done.setup_failures == named
    emit.assert_called_once_with(
        test_user.id,
        "expert_hired",
        _expert_hired(hired, template.id, failed_preloads_count=1),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_idempotent_rehire_does_not_reemit_expert_hired(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    await experts_db.hire_expert(test_user.id, template.id, None)
    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.hire_expert(test_user.id, template.id, None)
    emit.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_reviving_archived_expert_emits_expert_hired(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)
    with patch.object(experts_db, "emit_funnel_event") as emit:
        revived = await experts_db.hire_expert(test_user.id, template.id, None)
    emit.assert_called_once_with(
        test_user.id, "expert_hired", _expert_hired(revived, template.id)
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_reviving_a_failed_setup_counts_the_hire_once_setup_settles(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[slv_id])
    with patch.object(
        experts_db.library_db,
        "add_store_agent_to_library",
        new_callable=AsyncMock,
        side_effect=RuntimeError("install exploded"),
    ):
        hired = await experts_db.hire_expert(test_user.id, template.id, None)
        assert hired.expert.setup_status == "failed"
        await experts_db.archive_expert(test_user.id, hired.expert.id)
        with patch.object(experts_db, "emit_funnel_event") as emit:
            revived = await experts_db.hire_expert(test_user.id, template.id, None)

    # Kills: emitting from the request before the re-claimed setup has run.
    emit.assert_called_once_with(
        test_user.id,
        "expert_hired",
        _expert_hired(revived, template.id, failed_preloads_count=1),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_concurrent_revival_emits_expert_hired_once(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)

    with patch.object(experts_db, "emit_funnel_event") as emit:
        first, second = await asyncio.gather(
            experts_db.hire_expert(test_user.id, template.id, None),
            experts_db.hire_expert(test_user.id, template.id, None),
        )

    assert first.expert.id == hired.expert.id
    assert second.expert.id == hired.expert.id
    assert not first.expert.is_archived
    assert not second.expert.is_archived
    emit.assert_called_once_with(
        test_user.id, "expert_hired", _expert_hired(first, template.id)
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_archive_expert_emits_expert_fired(server: SpinTestServer, test_user):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.archive_expert(test_user.id, hired.expert.id)
    emit.assert_called_once_with(
        test_user.id, "expert_fired", {"expert_id": hired.expert.id}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_rearchive_does_not_reemit_expert_fired(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.archive_expert(test_user.id, hired.expert.id)
    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.archive_expert(test_user.id, hired.expert.id)
    emit.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_archive_unknown_expert_still_raises(server: SpinTestServer, test_user):
    with patch.object(experts_db, "emit_funnel_event") as emit:
        with pytest.raises(experts_db.ExpertNotFoundError):
            await experts_db.archive_expert(test_user.id, "missing-expert-id")
    emit.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_emits_workflow_installed(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.install_workflow(
            test_user.id, hired.expert.id, store_listing_version_id=slv_id
        )
    emit.assert_called_once_with(
        test_user.id,
        "workflow_installed_on_expert",
        {
            "expert_id": hired.expert.id,
            "workflow_source": "marketplace",
            "store_listing_version_id": slv_id,
        },
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_emits_for_the_library_source_too(
    server: SpinTestServer, test_user
):
    """Installing one of the caller's own library agents is the same funnel
    step as installing a marketplace listing, and must be counted as one."""
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    library_agent = await experts_db.library_db.add_store_agent_to_library(
        slv_id, test_user.id
    )

    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.install_workflow(
            test_user.id, hired.expert.id, library_agent_id=library_agent.id
        )
    emit.assert_called_once_with(
        test_user.id,
        "workflow_installed_on_expert",
        {
            "expert_id": hired.expert.id,
            "workflow_source": "library",
            "library_agent_id": library_agent.id,
        },
    )

    # A repeat install is the same attachment, so it is not a second step.
    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.install_workflow(
            test_user.id, hired.expert.id, library_agent_id=library_agent.id
        )
    emit.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_install_workflow_race_returns_winner_without_emitting(
    server: SpinTestServer, test_user
):
    slv_id = await _seed_store_listing(server)
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    winner = await experts_db.install_workflow(
        test_user.id, hired.expert.id, store_listing_version_id=slv_id
    )
    winner_row = await prisma.models.ExpertWorkflow.prisma().find_first(
        where={"id": winner.id}, include=experts_db._WORKFLOW_ROW_INCLUDE
    )
    assert winner_row is not None
    workflow_client = MagicMock(
        find_first=AsyncMock(side_effect=[None, winner_row]),
        create=AsyncMock(side_effect=prisma.errors.UniqueViolationError({})),
    )

    with (
        patch.object(
            prisma.models.ExpertWorkflow,
            "prisma",
            return_value=workflow_client,
        ),
        patch.object(
            experts_db.library_db,
            "add_store_agent_to_library",
            new_callable=AsyncMock,
            return_value=SimpleNamespace(
                id=winner.library_agent_id, graph_id=winner.graph_id
            ),
        ),
        patch.object(experts_db, "emit_funnel_event") as emit,
    ):
        raced = await experts_db.install_workflow(
            test_user.id, hired.expert.id, store_listing_version_id=slv_id
        )

    assert raced.id == winner.id
    emit.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_emits_writing_style_when_voice_is_first_added(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.update_soul(
            test_user.id,
            hired.expert.id,
            ExpertSoulUpdate(
                name="Mara",
                identity="You are Mara, a thoughtful strategist.",
                voice_preferences="Warm, concise, and direct.",
                boundaries="Never invent customer evidence.",
            ),
        )
    emit.assert_called_once_with(
        test_user.id, "writing_style_added", {"expert_id": hired.expert.id}
    )


@pytest.mark.parametrize(
    "next_voice",
    ["", "Deliberate, detailed, and formal."],
    ids=["removed", "replaced"],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_skips_writing_style_when_existing_voice_changes(
    server: SpinTestServer, test_user, next_voice: str
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.update_soul(
        test_user.id,
        hired.expert.id,
        ExpertSoulUpdate(
            name="Mara",
            identity="You are Mara, a thoughtful strategist.",
            voice_preferences="Warm, concise, and direct.",
            boundaries="Never invent customer evidence.",
        ),
    )

    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.update_soul(
            test_user.id,
            hired.expert.id,
            ExpertSoulUpdate(
                name="Mara",
                identity="You are Mara, a thoughtful strategist.",
                voice_preferences=next_voice,
                boundaries="Never invent customer evidence.",
            ),
        )

    emit.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_copilot_soul_patch_emits_writing_style_on_first_add(
    server: SpinTestServer, test_user
):
    """The copilot's Soul-edit path writes voicePreferences without going
    through update_soul, so it needs the same first-add gate."""
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    await experts_db.update_soul_fields(
        test_user.id, hired.expert.id, voice_preferences=""
    )
    with patch.object(experts_db, "emit_funnel_event") as emit:
        applied = await experts_db.update_soul_fields_if_current(
            test_user.id,
            hired.expert.id,
            voice_preferences="Warm, concise, and direct.",
            expected_voice_preferences="",
        )
    assert applied
    emit.assert_called_once_with(
        test_user.id, "writing_style_added", {"expert_id": hired.expert.id}
    )

    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.update_soul_fields_if_current(
            test_user.id,
            hired.expert.id,
            voice_preferences="Warm and brief.",
            expected_voice_preferences="Warm, concise, and direct.",
        )
    emit.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_update_soul_skips_writing_style_when_voice_unchanged(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    voice = "Warm, concise, and direct."
    await experts_db.update_soul(
        test_user.id,
        hired.expert.id,
        ExpertSoulUpdate(
            name="Mara",
            identity="You are Mara, a thoughtful strategist.",
            voice_preferences=voice,
            boundaries="Never invent customer evidence.",
        ),
    )
    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.update_soul(
            test_user.id,
            hired.expert.id,
            ExpertSoulUpdate(
                name="Mara Two",
                identity="You are Mara, refreshed.",
                voice_preferences=voice,
                boundaries="Never invent customer evidence.",
            ),
        )
    emit.assert_not_called()


# =============================================================================
# Routines: the lifecycle against a real database
# =============================================================================


def _fake_scheduler() -> AsyncMock:
    """Stands in for the scheduler service, which these tests do not run.

    Each ``add_copilot_turn_schedule`` hands back a distinct id, so a test can
    tell one-job-per-cron from one-job-reused.
    """
    scheduler = AsyncMock()
    counter = itertools.count(1)
    scheduler.add_copilot_turn_schedule = AsyncMock(
        side_effect=lambda **_: SimpleNamespace(id=f"routine-sched-{next(counter)}")
    )
    scheduler.pause_schedule = AsyncMock(return_value=True)
    scheduler.resume_schedule = AsyncMock(return_value=True)
    scheduler.delete_schedule = AsyncMock(return_value=None)
    scheduler.get_execution_schedules = AsyncMock(return_value=[])
    return scheduler


async def _template_with_routine(**overrides) -> prisma.models.Expert:
    """A roster template shipping one proposal, off and reaching nothing."""
    template = await _seed_template(name="Routiner", preload_listings=[])
    data: prisma.types.ExpertRoutineCreateInput = {
        "expertId": template.id,
        "key": "queue-sweep",
        "title": "Sweep the queue",
        "prompt": "Read the queue and stage a draft per item.",
        "crons": ["H 9 * * 1-5"],
        "asks": ["Where is the queue?"],
        **overrides,
    }
    await prisma.models.ExpertRoutine.prisma().create(data=data)
    return template


@pytest.mark.asyncio(loop_scope="session")
async def test_hire_copies_routines_switched_off_with_no_schedule(
    server: SpinTestServer, test_user
):
    """The whole promise of a seeded routine: it arrives, and it does nothing
    until somebody says so. A row with a scheduleId here would be a cadence
    firing unattended from the day of hire."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    installed = await experts_db.list_routines(test_user.id, hired.expert.id)
    assert [r.key for r in installed] == ["queue-sweep"]
    assert installed[0].enabled is False
    assert installed[0].customized is False
    assert installed[0].grants_credentials is False
    # The line the fire-time mute reads: somebody else wrote this prompt.
    assert installed[0].source == "TEMPLATE"
    rows = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": hired.expert.id}
    )
    assert rows[0].scheduleIds == []
    assert rows[0].sessionId is None


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_with_unanswered_asks_refuses_to_be_scheduled(
    server: SpinTestServer, test_user
):
    """Enabling straight off the template would run somebody's account against
    a guess, every weekday, with nobody watching."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.list_routines(test_user.id, hired.expert.id)

    with pytest.raises(routines.RoutineUnansweredAsksError):
        await experts_db.enable_routine(test_user.id, hired.expert.id, installed[0].id)

    rows = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"id": installed[0].id}
    )
    assert rows[0].enabledAt is None
    assert rows[0].scheduleIds == []


@pytest.mark.asyncio(loop_scope="session")
async def test_routine_refusals_cross_the_database_manager_rpc_at_once(
    server: SpinTestServer, test_user
):
    """The copilot tool reaches these over RPC, where an unmapped type was a 500
    retried for ~48 minutes and then raised as one the tool never catches."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.list_routines(test_user.id, hired.expert.id)
    client = get_database_manager_async_client()
    # Untimed: the server may still be starting, and that is not what is measured.
    await client.health_check_async()

    # An expert's routine named from the account's own scope: prod's shape.
    with pytest.raises(routines.RoutineNotFoundError):
        await asyncio.wait_for(
            client.enable_routine(test_user.id, None, installed[0].id), timeout=10
        )
    with pytest.raises(routines.RoutineUnansweredAsksError):
        await asyncio.wait_for(
            client.enable_routine(test_user.id, hired.expert.id, installed[0].id),
            timeout=10,
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_schedule_routine_answers_another_scopes_routine_at_once_over_rpc(
    server: SpinTestServer, test_user
):
    """Naming an integration sends the tool through the account-pin step first,
    which reads the routine and passes pins over RPC before the refusal."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.list_routines(test_user.id, hired.expert.id)
    client = get_database_manager_async_client()
    await client.health_check_async()

    with patch("backend.copilot.tools.routines.experts_db", return_value=client):
        result = await asyncio.wait_for(
            ScheduleRoutineTool()._execute(
                test_user.id,
                ChatSession.new(test_user.id, dry_run=False),
                routine_id=installed[0].id,
                enabled=True,
                integrations=["github"],
            ),
            timeout=10,
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "routine_not_found"


@pytest.mark.asyncio(loop_scope="session")
async def test_enabling_a_routine_resolves_it_and_creates_one_job_per_cron(
    server: SpinTestServer, test_user
):
    template = await _template_with_routine(crons=["H 9 * * 1-5", "H 13 * * 1-5"])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.list_routines(test_user.id, hired.expert.id)

    with patch.object(
        routine_jobs, "get_scheduler_client", return_value=_fake_scheduler()
    ):
        enabled = await experts_db.enable_routine(
            test_user.id,
            hired.expert.id,
            installed[0].id,
            prompt="Read the support queue and stage a draft per ticket.",
        )

    assert enabled.enabled is True
    assert enabled.customized is True
    assert enabled.prompt.startswith("Read the support queue")
    # H is resolved before anything reaches APScheduler, which has never heard
    # of it. Asserted against the resolver rather than "the two minutes
    # differ": the minute is one byte of a digest modulo 60, so two fire times
    # of one routine collide about once in sixty runs, and that assertion
    # failed on its own with nothing changed.
    assert all(not c.startswith("H ") for c in enabled.crons)
    assert enabled.crons == [
        routine_jobs.spread_cron(cron, seed=f"{test_user.id}:queue-sweep:{index}")
        for index, cron in enumerate(["H 9 * * 1-5", "H 13 * * 1-5"])
    ]
    rows = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"id": installed[0].id}
    )
    assert len(rows[0].scheduleIds) == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_a_roster_edit_never_rewrites_a_routine_that_is_running(
    server: SpinTestServer, test_user
):
    """The rule the whole sync hangs on: once a routine is on, or once its
    owner has changed anything about it, what it does is theirs."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.list_routines(test_user.id, hired.expert.id)
    with patch.object(
        routine_jobs, "get_scheduler_client", return_value=_fake_scheduler()
    ):
        await experts_db.enable_routine(
            test_user.id, hired.expert.id, installed[0].id, prompt="The owner's words."
        )

    entry: seed.RosterEntry = {
        **_roster_entry(name=template.name),
        "routines": [
            {
                "key": "queue-sweep",
                "title": "Rewritten by the roster",
                "prompt": "The roster's words.",
                "crons": ["H 6 * * *"],
                "asks": [],
                "session_mode": "THREAD",
            }
        ],
    }
    await seed._sync_hired_routines(template.id, entry)

    after = await experts_db.list_routines(test_user.id, hired.expert.id)
    assert after[0].prompt == "The owner's words."
    assert after[0].title == "Sweep the queue"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_roster_edit_refreshes_a_routine_offer_nobody_has_taken(
    server: SpinTestServer, test_user
):
    """The other half of the same rule: an untouched, still-off proposal is an
    offer, and refreshing an offer reaches people who hired last month."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    entry: seed.RosterEntry = {
        **_roster_entry(name=template.name),
        "routines": [
            {
                "key": "queue-sweep",
                "title": "Sweep the queue, better worded",
                "prompt": "The roster's improved words.",
                "crons": ["H 6 * * *"],
                "asks": ["Where is the queue?"],
                "session_mode": "THREAD",
            }
        ],
    }
    await seed._sync_hired_routines(template.id, entry)

    after = await experts_db.list_routines(test_user.id, hired.expert.id)
    assert after[0].title == "Sweep the queue, better worded"
    assert after[0].enabled is False


@pytest.mark.asyncio(loop_scope="session")
async def test_an_expert_can_record_a_routine_it_agreed_in_conversation(
    server: SpinTestServer, test_user
):
    """A raised expert has no template, so this is the only way it gets any
    standing work at all."""
    template = await _seed_template(name="Routineless", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    created = await experts_db.create_routine(
        test_user.id,
        hired.expert.id,
        title="Morning triage",
        prompt="Read overnight tickets and rank them.",
        crons=["H 8 * * 1-5"],
        session_mode="FRESH",
    )

    assert created.key is None
    assert created.enabled is False
    assert created.customized is True
    assert created.session_mode == "FRESH"
    # No third party in the prompt, so it is not muted like a template.
    assert created.source == "OWNER"
    assert created.grants_credentials is True
    assert [
        r.id for r in await experts_db.list_routines(test_user.id, hired.expert.id)
    ] == [created.id]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_create_sent_again_records_it_once(
    server: SpinTestServer, test_user, monkeypatch
):
    """A one-shot routine, keyed by the id its caller minted. Its answer is
    lost, and the client sends it again once its time has passed: the
    resend finds the routine its first send recorded, before the time is
    checked, and answers with it. Two sends of another at once, both held at
    their insert behind the expert's row, record it once too."""
    template = await _seed_template(name="Once", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    sent_at = datetime.now(timezone.utc)

    def send(routine_id: str):
        return experts_db.create_routine(
            test_user.id,
            hired.expert.id,
            title="Call the bank",
            prompt="Remind me to call the bank.",
            run_at=sent_at + timedelta(minutes=5),
            routine_id=routine_id,
        )

    first_key, raced_key = str(uuid.uuid4()), str(uuid.uuid4())
    first = await send(first_key)

    class _Later(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return sent_at + timedelta(minutes=10)

    with monkeypatch.context() as later:
        later.setattr(routines, "datetime", _Later)
        resent = await send(first_key)

    async with row_held("Expert", hired.expert.id) as held:
        racing = asyncio.gather(send(raced_key), send(raced_key))
        try:
            await held.let_go(2)
        finally:
            raced = await racing

    rows = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": hired.expert.id, "source": "OWNER"}
    )
    assert {
        "answered": [first.id, resent.id, *(routine.id for routine in raced)],
        "rows": sorted(row.id for row in rows),
    } == {
        "answered": [first_key, first_key, raced_key, raced_key],
        "rows": sorted([first_key, raced_key]),
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_create_sent_again_for_an_expert_since_archived_is_refused(
    server: SpinTestServer, test_user
):
    """The resend is checked as its first send was, before its routine is
    looked up: once the expert is archived, the resend is refused, not
    answered with the routine its first send recorded."""
    template = await _seed_template(name="Gone", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    key = str(uuid.uuid4())

    def send():
        return experts_db.create_routine(
            test_user.id,
            hired.expert.id,
            title="Morning triage",
            prompt="Read overnight tickets and rank them.",
            crons=["H 8 * * 1-5"],
            routine_id=key,
        )

    first = await send()
    await experts_db.archive_expert(test_user.id, hired.expert.id)

    with pytest.raises(routines.RoutineNotFoundError):
        await send()
    assert first.id == key


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_keeps_the_account_it_was_set_up_on(
    server: SpinTestServer, test_user
):
    """The account picked in the chat lives on the row, so switching the
    routine off and on again, or rewording it, keeps running on it
    (SECRT-2804). Re-enabling without naming pins leaves them alone."""
    template = await _seed_template(name="Briefer", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    work = CredentialPin(id="exa-new", title="Work")

    created = await experts_db.create_routine(
        test_user.id,
        hired.expert.id,
        title="Morning briefing",
        prompt="Search Exa for AI news.",
        crons=["H 8 * * *"],
        credential_pins={"exa": work},
    )
    assert created.credential_pins == {"exa": work}

    with patch.object(
        routine_jobs, "get_scheduler_client", return_value=_fake_scheduler()
    ):
        reworded = await experts_db.enable_routine(
            test_user.id, hired.expert.id, created.id, prompt="Search Exa daily."
        )
        assert reworded.credential_pins == {"exa": work}
        moved = await experts_db.enable_routine(
            test_user.id,
            hired.expert.id,
            created.id,
            credential_pins={"exa": CredentialPin(id="exa-old", title="Personal")},
        )
    assert moved.credential_pins["exa"].id == "exa-old"
    assert (await experts_db.get_routine(created.id)).credential_pins[
        "exa"
    ].id == "exa-old"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_belongs_to_its_owner_only(
    server: SpinTestServer, test_user, other_user
):
    """The routine id is the only handle a caller needs, so it is the only
    thing standing between somebody and another account's standing work."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.list_routines(test_user.id, hired.expert.id)

    with (
        patch.object(
            routine_jobs, "get_scheduler_client", return_value=_fake_scheduler()
        ),
        pytest.raises(routines.RoutineNotFoundError),
    ):
        await experts_db.enable_routine(
            other_user.id, hired.expert.id, installed[0].id, prompt="Mine now."
        )
    with pytest.raises(routines.RoutineNotFoundError):
        await experts_db.create_routine(
            other_user.id,
            hired.expert.id,
            title="Mine now",
            prompt="Do my bidding.",
            crons=["H 8 * * *"],
        )
    assert await experts_db.list_routines(other_user.id, hired.expert.id) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_archiving_stops_routines_and_re_hire_resumes_exactly_those(
    server: SpinTestServer, test_user
):
    """Archiving has to stop a routine re-arming forever, and re-hire has to
    bring back what archiving stopped — never one switched off on purpose."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.list_routines(test_user.id, hired.expert.id)
    scheduler = _fake_scheduler()
    with patch.object(routine_jobs, "get_scheduler_client", return_value=scheduler):
        running = await experts_db.enable_routine(
            test_user.id, hired.expert.id, installed[0].id, prompt="Running."
        )
    off = await experts_db.create_routine(
        test_user.id,
        hired.expert.id,
        title="Left off",
        prompt="Off.",
        crons=["H 7 * * *"],
    )

    with (
        patch.object(routine_jobs, "get_scheduler_client", return_value=scheduler),
        patch.object(scheduling, "get_scheduler_client", return_value=scheduler),
    ):
        await experts_db.archive_expert(test_user.id, hired.expert.id)
    paused = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": hired.expert.id}
    )
    by_id = {row.id: row for row in paused}
    assert by_id[running.id].pausedByExpertArchive is True
    assert by_id[off.id].pausedByExpertArchive is False

    with (
        patch.object(routine_jobs, "get_scheduler_client", return_value=scheduler),
        patch.object(scheduling, "get_scheduler_client", return_value=scheduler),
    ):
        await experts_db.hire_expert(test_user.id, template.id, None)
    revived = {
        row.id: row
        for row in await prisma.models.ExpertRoutine.prisma().find_many(
            where={"expertId": hired.expert.id}
        )
    }
    assert revived[running.id].pausedByExpertArchive is False
    assert revived[running.id].enabledAt is not None
    assert revived[off.id].enabledAt is None


@pytest.mark.asyncio(loop_scope="session")
async def test_the_account_holds_routines_of_its_own(server: SpinTestServer, test_user):
    """Otto is the platform's default assistant, not a row in ``Expert``, so
    its standing work hangs off the owner. Without this the only way to defer
    repeating work from an Otto chat was a follow-up pinned to whatever chat
    the user happened to be in."""
    created = await experts_db.create_routine(
        test_user.id,
        None,
        title="Weekly calendar read",
        prompt="Read the week ahead and flag the conflicts.",
        crons=["H 8 * * 1"],
    )

    assert created.expert_id is None
    assert created.source == "OWNER"
    assert [r.id for r in await experts_db.list_routines(test_user.id)] == [created.id]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_accounts_routines_and_an_experts_do_not_leak_into_each_other(
    server: SpinTestServer, test_user
):
    """``expertId IS NULL`` is load-bearing in the account query: without it,
    asking Otto for its routines would answer with every expert's as well."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    mine = await experts_db.create_routine(
        test_user.id, None, title="Mine", prompt="Mine.", crons=["H 8 * * 1"]
    )

    account = await experts_db.list_routines(test_user.id)
    expert = await experts_db.list_routines(test_user.id, hired.expert.id)
    assert [r.id for r in account] == [mine.id]
    assert [r.key for r in expert] == ["queue-sweep"]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_account_routine_belongs_to_one_account_only(
    server: SpinTestServer, test_user, other_user
):
    mine = await experts_db.create_routine(
        test_user.id, None, title="Mine", prompt="Mine.", crons=["H 8 * * 1"]
    )

    assert await experts_db.list_routines(other_user.id) == []
    with (
        patch.object(
            routine_jobs, "get_scheduler_client", return_value=_fake_scheduler()
        ),
        pytest.raises(routines.RoutineNotFoundError),
    ):
        await experts_db.enable_routine(
            other_user.id, None, mine.id, prompt="Mine now."
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_one_shot_gets_a_row_and_exactly_one_job(
    server: SpinTestServer, test_user
):
    """ "Check the deploy at six" is a row like anything else, so it can be
    listed, reworded and cancelled — and later counted."""
    run_at = datetime.now(timezone.utc) + timedelta(hours=2)
    created = await experts_db.create_routine(
        test_user.id,
        None,
        title="Check the deploy",
        prompt="Check whether the deploy finished.",
        run_at=run_at,
    )
    scheduler = _fake_scheduler()
    with patch.object(routine_jobs, "get_scheduler_client", return_value=scheduler):
        enabled = await experts_db.enable_routine(test_user.id, None, created.id)

    assert enabled.crons == []
    assert enabled.run_at is not None
    assert enabled.enabled is True
    assert len(scheduler.add_copilot_turn_schedule.await_args_list) == 1
    call = scheduler.add_copilot_turn_schedule.await_args.kwargs
    assert call["cron"] is None
    assert call["run_at"] is not None
    assert call["routine_id"] == created.id


@pytest.mark.asyncio(loop_scope="session")
async def test_a_spent_one_shot_stops_reading_as_scheduled(
    server: SpinTestServer, test_user
):
    """APScheduler drops the job once it fires. The row outlives it on purpose,
    so something has to say it has run — otherwise it goes on describing itself
    as scheduled for a time that has passed."""
    created = await experts_db.create_routine(
        test_user.id,
        None,
        title="Check the deploy",
        prompt="Check it.",
        run_at=datetime.now(timezone.utc) + timedelta(hours=2),
    )
    with patch.object(
        routine_jobs, "get_scheduler_client", return_value=_fake_scheduler()
    ):
        await experts_db.enable_routine(test_user.id, None, created.id)

    await experts_db.record_routine_fired(created.id)

    after = await experts_db.list_routines(test_user.id)
    assert after[0].enabled is False
    assert after[0].run_at is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_firing_a_recurring_routine_does_not_spend_it(
    server: SpinTestServer, test_user
):
    """A cadence's next run is the point of it; only a one-shot is spent."""
    created = await experts_db.create_routine(
        test_user.id, None, title="Weekly", prompt="Weekly.", crons=["H 8 * * 1"]
    )
    with patch.object(
        routine_jobs, "get_scheduler_client", return_value=_fake_scheduler()
    ):
        await experts_db.enable_routine(test_user.id, None, created.id)

    await experts_db.record_routine_fired(created.id)

    assert (await experts_db.list_routines(test_user.id))[0].enabled is True


@pytest.mark.asyncio(loop_scope="session")
async def test_re_arming_a_one_shot_at_a_time_that_has_passed_is_refused(
    server: SpinTestServer, test_user
):
    """Firing immediately and never firing are both plausible readings of a
    past time, and neither is what the owner asked for."""
    created = await experts_db.create_routine(
        test_user.id,
        None,
        title="Check the deploy",
        prompt="Check it.",
        run_at=datetime.now(timezone.utc) + timedelta(hours=2),
    )
    with (
        patch.object(
            routine_jobs, "get_scheduler_client", return_value=_fake_scheduler()
        ),
        pytest.raises(ValueError),
    ):
        await experts_db.enable_routine(
            test_user.id,
            None,
            created.id,
            run_at=datetime.now(timezone.utc) - timedelta(minutes=1),
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_runs_on_a_cadence_or_at_a_time_but_not_both(
    server: SpinTestServer, test_user
):
    with pytest.raises(ValueError):
        await experts_db.create_routine(
            test_user.id,
            None,
            title="Both",
            prompt="Both.",
            crons=["H 8 * * 1"],
            run_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )
    with pytest.raises(ValueError):
        await experts_db.create_routine(
            test_user.id, None, title="Neither", prompt="Neither."
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_losing_its_last_job_switches_a_routine_off(
    server: SpinTestServer, test_user
):
    """The fire path removes a job whose chat is gone. A row left saying it is
    on with nothing behind it is the one state the owner cannot act on: the UI
    offers to switch off something that is already not running."""
    created = await experts_db.create_routine(
        test_user.id,
        None,
        title="Pinned somewhere deleted",
        prompt="Read it.",
        crons=["H 8 * * 1", "H 13 * * 1"],
    )
    with patch.object(
        routine_jobs, "get_scheduler_client", return_value=_fake_scheduler()
    ):
        await experts_db.enable_routine(test_user.id, None, created.id)
    row = await prisma.models.ExpertRoutine.prisma().find_unique(
        where={"id": created.id}
    )
    assert row is not None
    first, second = row.scheduleIds

    await experts_db.mark_routine_unscheduled(created.id, first)
    # One fire time lost out of two is still a running routine.
    assert (await experts_db.list_routines(test_user.id))[0].enabled is True

    await experts_db.mark_routine_unscheduled(created.id, second)
    after = await experts_db.list_routines(test_user.id)
    assert after[0].enabled is False
    assert (
        await prisma.models.ExpertRoutine.prisma().find_unique(where={"id": created.id})
    ).scheduleIds == []


@pytest.mark.asyncio(loop_scope="session")
async def test_an_unknown_schedule_id_leaves_the_routine_alone(
    server: SpinTestServer, test_user
):
    """The cleanup is keyed on a job the row actually holds, so a stale or
    replayed call cannot switch off a routine that is running fine."""
    created = await experts_db.create_routine(
        test_user.id, None, title="Fine", prompt="Fine.", crons=["H 8 * * 1"]
    )
    with patch.object(
        routine_jobs, "get_scheduler_client", return_value=_fake_scheduler()
    ):
        await experts_db.enable_routine(test_user.id, None, created.id)

    await experts_db.mark_routine_unscheduled(created.id, "some-other-job")

    assert (await experts_db.list_routines(test_user.id))[0].enabled is True


@pytest.mark.asyncio(loop_scope="session")
async def test_the_last_job_of_a_routine_that_stored_no_filter_marks_it_lost(
    server: SpinTestServer, test_user
):
    """The row is matched on its filter being NULL, which only a real database
    can show."""
    created = await experts_db.create_routine(
        test_user.id, None, title="Older", prompt="Read it.", crons=["H 8 * * 1"]
    )
    table = prisma.models.ExpertRoutine.prisma()
    await table.update(where={"id": created.id}, data={"scheduleIds": ["job-1"]})

    await experts_db.mark_routine_unscheduled(created.id, "job-1")

    row = await table.find_unique_or_raise(where={"id": created.id})
    assert row.scheduleIds == []
    assert row.permissions == routine_jobs.LOST_FILTER


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_never_switched_on_can_be_deleted(
    server: SpinTestServer, test_user
):
    """Its job list is NULL in the database, not empty."""
    created = await experts_db.create_routine(
        test_user.id, None, title="Unused", prompt="Read it.", crons=["H 8 * * 1"]
    )
    with patch.object(routines, "get_scheduler_client", return_value=_fake_scheduler()):
        await routines.delete_routine(test_user.id, None, created.id)

    assert await experts_db.list_routines(test_user.id) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_changing_a_running_routines_cadence_retires_the_old_jobs(
    server: SpinTestServer, test_user
):
    """Editing in place is the point of the row — the routine keeps its thread
    and its history. But the jobs behind it are replaced, and an old one left
    armed would go on firing the cadence the owner just changed away from,
    forever, with the row insisting it runs at the new time."""
    created = await experts_db.create_routine(
        test_user.id, None, title="Morning", prompt="Read it.", crons=["H 8 * * 1"]
    )
    scheduler = _fake_scheduler()
    with patch.object(routine_jobs, "get_scheduler_client", return_value=scheduler):
        await experts_db.enable_routine(test_user.id, None, created.id)
        first = (
            await prisma.models.ExpertRoutine.prisma().find_unique(
                where={"id": created.id}
            )
        ).scheduleIds
        await experts_db.enable_routine(
            test_user.id, None, created.id, crons=["H 17 * * 5"]
        )

    deleted = {c.args[0] for c in scheduler.delete_schedule.await_args_list}
    assert set(first) <= deleted
    after = await prisma.models.ExpertRoutine.prisma().find_unique(
        where={"id": created.id}
    )
    assert after is not None
    assert not set(after.scheduleIds) & set(first)
    assert after.crons[0].endswith(" 17 * * 5")


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_switched_off_can_be_switched_back_on(
    server: SpinTestServer, test_user
):
    """The asks are answered once and the answers live in the row. Reading only
    the current call meant a routine that was set up, run, and switched off
    could never run again: its questions are still listed, and there is no way
    to answer them a second time."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.list_routines(test_user.id, hired.expert.id)
    scheduler = _fake_scheduler()
    with patch.object(routine_jobs, "get_scheduler_client", return_value=scheduler):
        await experts_db.enable_routine(
            test_user.id,
            hired.expert.id,
            installed[0].id,
            prompt="Read the support queue.",
        )
        # The switch-off lists the jobs it is about to delete, which ran with
        # no filter. A listing missing them would read as a filter lost.
        scheduler.get_execution_schedules.return_value = [
            SimpleNamespace(
                id=f"routine-sched-{n}", kind="copilot_turn", permissions=None
            )
            for n in range(1, scheduler.add_copilot_turn_schedule.await_count + 1)
        ]
        await experts_db.disable_routine(test_user.id, hired.expert.id, installed[0].id)
        again = await experts_db.enable_routine(
            test_user.id, hired.expert.id, installed[0].id
        )

    assert again.enabled is True
    # And it comes back as what the owner set up, not as the template's draft.
    assert again.prompt == "Read the support queue."


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_proposal_nobody_answered_still_refuses(
    server: SpinTestServer, test_user
):
    """The other half: relaxing the check must not let an untouched template
    routine schedule itself against guesses."""
    template = await _template_with_routine()
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    installed = await experts_db.list_routines(test_user.id, hired.expert.id)

    with pytest.raises(routines.RoutineUnansweredAsksError):
        await experts_db.enable_routine(test_user.id, hired.expert.id, installed[0].id)


# ─── Approval mode ─────────────────────────────────────────────────────


@pytest.mark.asyncio(loop_scope="session")
async def test_update_autopilot_mode_persists_per_expert(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)
    assert hired.expert.autopilot_mode is None

    with patch.object(experts_db, "emit_funnel_event") as emit:
        updated = await experts_db.update_autopilot_mode(
            test_user.id, hired.expert.id, "ask_first"
        )

    assert updated.autopilot_mode == "ask_first"
    emit.assert_not_called()
    reloaded = await experts_db.get_expert(test_user.id, hired.expert.id)
    assert reloaded is not None
    assert reloaded.autopilot_mode == "ask_first"
    assert (
        await experts_db.get_autopilot_mode(test_user.id, hired.expert.id)
        == "ask_first"
    )
    identities = await experts_db.list_expert_identities(test_user.id)
    identity = next(item for item in identities if item.id == hired.expert.id)
    assert identity.autopilot_mode == "ask_first"

    cleared = await experts_db.update_autopilot_mode(
        test_user.id, hired.expert.id, None
    )
    assert cleared.autopilot_mode is None


@pytest.mark.asyncio(loop_scope="session")
async def test_setting_unsupervised_at_expert_level_is_audited(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with patch.object(experts_db, "emit_funnel_event") as emit:
        await experts_db.update_autopilot_mode(
            test_user.id, hired.expert.id, "unsupervised"
        )

    emit.assert_called_once_with(
        test_user.id,
        PostHogEvent.EXPERT_MODE_SET_UNSUPERVISED,
        {"expert_id": hired.expert.id},
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_update_autopilot_mode_is_owner_only_and_hire_only(
    server: SpinTestServer, test_user, other_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.update_autopilot_mode(other_user.id, hired.expert.id, "auto")
    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.update_autopilot_mode(test_user.id, template.id, "auto")
    assert await experts_db.get_autopilot_mode(other_user.id, hired.expert.id) is None

    await experts_db.archive_expert(test_user.id, hired.expert.id)
    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.update_autopilot_mode(
            test_user.id, hired.expert.id, "ask_first"
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_hiring_copies_no_autopilot_mode_and_junk_reads_as_default(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    await prisma.models.Expert.prisma().update(
        where={"id": template.id}, data={"autopilotMode": "unsupervised"}
    )

    hired = await experts_db.hire_expert(test_user.id, template.id, None)

    assert hired.expert.autopilot_mode is None
    await prisma.models.Expert.prisma().update(
        where={"id": hired.expert.id}, data={"autopilotMode": "not-a-mode"}
    )
    assert await experts_db.get_autopilot_mode(test_user.id, hired.expert.id) is None
    identities = await experts_db.list_expert_identities(test_user.id)
    identity = next(item for item in identities if item.id == hired.expert.id)
    assert identity.autopilot_mode is None


# =============================================================================
# Wallet checklist: the marketplace step
# =============================================================================


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "surface, ticks",
    [("expert_page", True), ("copilot", True), ("onboarding", False), (None, False)],
)
async def test_only_a_hire_the_user_made_ticks_the_marketplace_step(
    server: SpinTestServer, test_user, surface, ticks
):
    template = await _seed_template(name="Maria", preload_listings=[])

    await experts_db.hire_expert(test_user.id, template.id, None, surface)

    assert await _marketplace_step_state(test_user.id) == (ticks, ticks)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_onboarding_hire_ticks_the_step_only_once_rehired_after_firing(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    hired = await experts_db.hire_expert(test_user.id, template.id, None, "onboarding")

    await experts_db.hire_expert(test_user.id, template.id, None, "expert_page")
    assert await _marketplace_step_state(test_user.id) == (False, False)

    await experts_db.archive_expert(test_user.id, hired.expert.id)
    await experts_db.hire_expert(test_user.id, template.id, None, "expert_page")
    assert await _marketplace_step_state(test_user.id) == (True, True)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_failure_to_record_the_step_never_fails_the_hire(
    server: SpinTestServer, test_user
):
    template = await _seed_template(name="Maria", preload_listings=[])
    failing = AsyncMock(side_effect=RuntimeError("redis is down"))

    with patch.object(experts_db, "complete_onboarding_step", failing):
        hired = await experts_db.hire_expert(
            test_user.id, template.id, None, "expert_page"
        )

    assert hired.expert.source_template_id == template.id
    await _record_marketplace_step()
    failing.assert_awaited_once_with(test_user.id, OnboardingStep.MARKETPLACE_ADD_AGENT)


async def _marketplace_step_state(user_id: str) -> tuple[bool, bool]:
    """(completed, rewarded) for the step, once the hire's recording has run."""
    await _record_marketplace_step()
    onboarding = await get_user_onboarding(user_id)
    step = OnboardingStep.MARKETPLACE_ADD_AGENT
    return step in onboarding.completedSteps, step in onboarding.rewardedFor


async def _record_marketplace_step() -> None:
    await asyncio.gather(
        *(
            task
            for task in _background_tasks
            if task.get_name().startswith("marketplace-step-")
        ),
        return_exceptions=True,
    )


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    ("stored_org", "stored_team"),
    [(None, None), ("other-org", "personal-team"), ("personal-org", "other-team")],
)
async def test_resolve_private_expert_tenancy_rejects_row_scope_mismatch(
    stored_org: str | None, stored_team: str | None
):
    manager = SimpleNamespace(
        find_first=AsyncMock(
            return_value=SimpleNamespace(
                id="expert-1", organizationId=stored_org, teamId=stored_team
            )
        )
    )
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=manager),
        patch.object(
            experts_db,
            "has_live_resource_access",
            new=AsyncMock(return_value=False),
        ),
        pytest.raises(experts_db.ExpertPrivateTenancyNotFoundError),
    ):
        await experts_db.resolve_private_expert_tenancy("owner-1", "expert-1")


# ─── Reset ────────────────────────────────────────────────────────────


async def _hire_with_history(user_id: str) -> tuple[str, prisma.models.Expert, str]:
    """A hire the owner has lived with: an edited soul, a routine of their
    own beside the template's, and a first thread. Returns the expert id,
    its template and the id of that thread."""
    template = await _seed_template(name="Maria", preload_listings=[])
    template = await prisma.models.Expert.prisma().update(
        where={"id": template.id},
        data={"boundaries": "Never invent statistics."},
    )
    assert template is not None
    await prisma.models.ExpertRoutine.prisma().create(
        data={
            "expertId": template.id,
            "key": "weekly-digest",
            "title": "Weekly digest",
            "prompt": "Summarise the week.",
            "crons": ["0 9 * * 1"],
        }
    )
    hired = await experts_db.hire_expert(user_id, template.id, None)
    expert_id = hired.expert.id
    await prisma.models.Expert.prisma().update(
        where={"id": expert_id},
        data={
            "name": "My Maria",
            "identity": "Remember the codeword HERON.",
            "boundaries": "Edited by the owner.",
        },
    )
    await prisma.models.ExpertRoutine.prisma().create(
        data={
            "expertId": expert_id,
            "key": "owner-routine",
            "title": "Owner routine",
            "prompt": "Check the inbox.",
            "crons": ["0 8 * * *"],
            "source": prisma.enums.ExpertRoutineSource.OWNER,
        }
    )
    kickoff = await copilot_model.get_or_create_expert_kickoff_session(
        user_id, expert_id, dry_run=False
    )
    return expert_id, template, kickoff.session_id


@pytest.fixture
def reset_externals():
    """The memory graph, its forget record and the E2B volume live outside the
    test database; PostHog too. ``forgetting`` notes whether each erase ran
    inside the recorded forget."""
    forget = SimpleNamespace(running=False, during_erases=[])

    @asynccontextmanager
    async def forgetting(user_id: str) -> AsyncIterator[None]:
        forget.running = True
        try:
            yield
        finally:
            forget.running = False

    async def erase_scope(scope: object, **kwargs: object) -> int:
        forget.during_erases.append(forget.running)
        return 12

    with (
        patch.object(
            expert_reset, "erase_scope", new=AsyncMock(side_effect=erase_scope)
        ) as erase,
        patch.object(expert_reset, "forgetting", new=forgetting),
        patch.object(
            expert_reset, "_erase_computer", new=AsyncMock(return_value=True)
        ) as computer,
        patch.object(expert_reset, "emit_funnel_event") as track,
    ):
        yield SimpleNamespace(
            erase=erase, computer=computer, track=track, forget=forget
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_reset_puts_a_hire_back_to_how_it_arrived(
    server: SpinTestServer, test_user, reset_externals
):
    expert_id, template, _ = await _hire_with_history(test_user.id)

    result = await expert_reset.reset_expert(test_user.id, expert_id)

    assert result.model_dump() == {
        # Erased first, and once more after the chats are archived.
        "memory_nodes_erased": 24,
        "computer_erased": True,
        "soul_reset": True,
        "routines_reset": 1,
        "chats_archived": 1,
        "approvals_cleared": 0,
    }
    # Both erases run inside one recorded forget, so a chat started between
    # them keeps no block recalled before the second.
    assert reset_externals.forget.during_erases == [True, True]
    assert [c.kwargs for c in reset_externals.erase.await_args_list] == [
        {"recorded": True},
        {"recorded": True},
    ]
    # One event per reset, with ids and counts only: no name, no chat text.
    reset_externals.track.assert_called_once_with(
        test_user.id,
        PostHogEvent.EXPERT_RESET,
        {"expert_id": expert_id, "template_id": template.id, **result.model_dump()},
    )
    scope = reset_externals.erase.await_args.args[0]
    assert (scope.owner_user_id, scope.expert_id) == (test_user.id, expert_id)
    reset_externals.computer.assert_awaited_once_with(expert_id)

    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    assert row is not None
    assert row.identity == template.identity
    assert row.boundaries == "Never invent statistics."
    # The user named it; the reset keeps the name.
    assert row.name == "My Maria"

    routines = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": expert_id}
    )
    assert [(r.key, r.enabledAt) for r in routines] == [("weekly-digest", None)]


@pytest.mark.asyncio(loop_scope="session")
async def test_reset_archives_the_chats_and_the_next_kickoff_starts_fresh(
    server: SpinTestServer, test_user, reset_externals
):
    expert_id, _, old_thread = await _hire_with_history(test_user.id)

    await expert_reset.reset_expert(test_user.id, expert_id)

    old = await prisma.models.ChatSession.prisma().find_unique(where={"id": old_thread})
    assert old is not None and old.archivedAt is not None
    listed = await copilot_db.get_user_chat_sessions(test_user.id, expert_id=expert_id)
    assert listed == []
    assert (
        await copilot_db.get_user_session_count(test_user.id, expert_id=expert_id) == 0
    )
    # The expert has no open thread, so it introduces itself again, in a new
    # thread rather than the archived one its kickoff id used to name.
    fresh = await copilot_model.get_or_create_expert_kickoff_session(
        test_user.id, expert_id, dry_run=False
    )
    assert fresh.session_id != old_thread
    assert fresh.archived_at is None
    again = await copilot_model.get_or_create_expert_kickoff_session(
        test_user.id, expert_id, dry_run=False
    )
    assert again.session_id == fresh.session_id


@pytest.mark.asyncio(loop_scope="session")
async def test_reset_refuses_someone_elses_expert(
    server: SpinTestServer, test_user, other_user, reset_externals
):
    expert_id, _, _ = await _hire_with_history(test_user.id)

    with pytest.raises(NotFoundError):
        await expert_reset.reset_expert(other_user.id, expert_id)

    reset_externals.erase.assert_not_awaited()
    reset_externals.computer.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_reset_stops_when_a_routine_job_cannot_be_deleted(
    server: SpinTestServer, test_user, reset_externals
):
    """Unlike switching a routine off, a reset deletes the row, so a job left
    behind would fire with nothing to stop it: the reset fails instead and
    the routine stays until a retry succeeds."""
    expert_id, _, _ = await _hire_with_history(test_user.id)
    await prisma.models.ExpertRoutine.prisma().update_many(
        where={"expertId": expert_id, "key": "owner-routine"},
        data={"scheduleIds": ["sched-live"], "enabledAt": datetime.now(timezone.utc)},
    )
    scheduler = MagicMock()
    scheduler.delete_schedule = AsyncMock(side_effect=RuntimeError("scheduler down"))

    with (
        patch.object(expert_reset, "get_scheduler_client", return_value=scheduler),
        pytest.raises(RuntimeError),
    ):
        await expert_reset.reset_expert(test_user.id, expert_id)

    kept = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": expert_id, "key": "owner-routine"}
    )
    assert [r.scheduleIds for r in kept] == [["sched-live"]]


@pytest.mark.asyncio(loop_scope="session")
async def test_reset_waits_for_a_turn_in_flight(
    server: SpinTestServer, test_user, reset_externals
):
    """A turn ending mid-reset would hand its conversation to memory
    ingestion after the erase, so a busy expert is not reset."""
    expert_id, _, thread = await _hire_with_history(test_user.id)
    await prisma.models.ChatSession.prisma().update(
        where={"id": thread},
        data={"chatStatus": prisma.enums.ChatSessionStatus.running},
    )

    with pytest.raises(expert_reset.ExpertBusyError):
        await expert_reset.reset_expert(test_user.id, expert_id)

    reset_externals.erase.assert_not_awaited()
    reset_externals.computer.assert_not_awaited()
    still_open = await prisma.models.ChatSession.prisma().find_unique(
        where={"id": thread}
    )
    assert still_open is not None and still_open.archivedAt is None


@pytest.mark.asyncio(loop_scope="session")
async def test_reset_stops_sharing_the_chats_it_archives(
    server: SpinTestServer, test_user, reset_externals
):
    """A shared chat's link stops serving once archived; the reset also runs
    the owner's stop-sharing cascade so runs shared through it close too."""
    expert_id, _, thread = await _hire_with_history(test_user.id)
    await prisma.models.ChatSession.prisma().update(
        where={"id": thread},
        data={
            "isShared": True,
            "shareToken": str(uuid.uuid4()),
            "sharedAt": datetime.now(timezone.utc),
        },
    )

    await expert_reset.reset_expert(test_user.id, expert_id)

    row = await prisma.models.ChatSession.prisma().find_unique(where={"id": thread})
    assert row is not None
    assert row.archivedAt is not None
    assert row.isShared is False
    assert row.shareToken is None


@pytest.mark.asyncio(loop_scope="session")
async def test_a_retried_reset_unshares_a_chat_an_earlier_one_archived(
    server: SpinTestServer, test_user, reset_externals
):
    """A reset interrupted between archiving and unsharing must not leave a
    chat archived but still shared: the retry picks it up."""
    expert_id, _, thread = await _hire_with_history(test_user.id)
    await prisma.models.ChatSession.prisma().update(
        where={"id": thread},
        data={
            "archivedAt": datetime.now(timezone.utc),
            "isShared": True,
            "shareToken": str(uuid.uuid4()),
            "sharedAt": datetime.now(timezone.utc),
        },
    )

    result = await expert_reset.reset_expert(test_user.id, expert_id)

    assert result.chats_archived == 0
    row = await prisma.models.ChatSession.prisma().find_unique(where={"id": thread})
    assert row is not None
    assert row.isShared is False
    assert row.shareToken is None


@pytest.mark.asyncio(loop_scope="session")
async def test_reset_declines_an_approval_waiting_in_needs_you(
    server: SpinTestServer, test_user, reset_externals
):
    """A held call waiting in the expert's chat shows in Needs you. Approving
    it after the reset would wake a turn in a chat that is gone, so the reset
    declines it, and answering it anyway says the chat was removed."""
    expert_id, _, thread = await _hire_with_history(test_user.id)
    card = f"copilot-node-gate-create_routine:{uuid.uuid4()}"
    await prisma.models.PendingHumanReview.prisma().create(
        data={
            "organizationId": "org-test",
            "nodeExecId": card,
            "userId": test_user.id,
            "chatSessionId": thread,
            "payload": SafeJson({"tool": "create_routine"}),
        }
    )
    elsewhere = await create_chat_session(test_user.id, dry_run=False)
    other_card = f"copilot-node-gate-create_routine:{uuid.uuid4()}"
    await prisma.models.PendingHumanReview.prisma().create(
        data={
            "organizationId": "org-test",
            "nodeExecId": other_card,
            "userId": test_user.id,
            "chatSessionId": elsewhere.session_id,
            "payload": SafeJson({"tool": "create_routine"}),
        }
    )

    result = await expert_reset.reset_expert(test_user.id, expert_id)

    assert result.approvals_cleared == 1
    declined = await prisma.models.PendingHumanReview.prisma().find_unique(
        where={"nodeExecId": card}
    )
    assert declined is not None
    assert (declined.status, declined.processed) == (
        prisma.enums.ReviewStatus.REJECTED,
        True,
    )
    # Needs you lists waiting reviews: the card is gone from it.
    waiting = await get_pending_reviews_for_user(test_user.id, page_size=100)
    assert card not in {review.node_exec_id for review in waiting}
    untouched = await prisma.models.PendingHumanReview.prisma().find_unique(
        where={"nodeExecId": other_card}
    )
    assert untouched is not None
    assert untouched.status == prisma.enums.ReviewStatus.WAITING

    with pytest.raises(HTTPException) as answered:
        await process_reviews(
            test_user.id, [ReviewItem(node_exec_id=card, approved=True)]
        )
    assert answered.value.status_code == 410
    assert answered.value.detail == {
        "type": "chat_removed",
        # Still on the team, so the page can offer a chat with them.
        "expert_id": expert_id,
        "expert_name": "My Maria",
        "message": "This chat was removed when My Maria was reset.",
    }
