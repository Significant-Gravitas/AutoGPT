import json
from datetime import date, datetime
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from backend.api.features.experts.avatar_catalog import resolve_avatar_url
from backend.api.features.experts.avatar_sources import (
    is_known_picture,
    is_own_host,
)
from backend.copilot.autopilot_mode import AutopilotMode
from backend.copilot.credential_selection import CredentialPins
from backend.data.expert_run_output import OutputType
from backend.data.skill_capacity import MAX_SKILLS_PER_EXPERT, skill_name_key

ExpertRunStatus = Literal[
    "incomplete",
    "queued",
    "running",
    "completed",
    "terminated",
    "failed",
    "review",
]

AI_DISCLOSURE_RULE = "The expert discloses that it is AI when acting externally."
# The platform gates outward calls only through the chat's approval gate, when
# it is on, so this is phrased as expert behaviour, not a platform guarantee.
EXTERNAL_ACTION_APPROVAL_RULE = "The expert asks for approval before acting externally."
# Dual-audience: this tuple is both Soul-drawer UI copy and injected LLM
# instruction text. Reword for one audience without silently breaking the other.
PROTECTED_SOUL_RULES = (AI_DISCLOSURE_RULE, EXTERNAL_ACTION_APPROVAL_RULE)

EXPERT_NAME_MAX_LENGTH = 100
EXPERT_TAGLINE_MAX_LENGTH = 160
EXPERT_IDENTITY_MAX_LENGTH = 10_000
_EXPERT_SOUL_TEXT_MAX_LENGTH = 4_000
EXPERT_COLOR_MAX_LENGTH = 32
EXPERT_AVATAR_URL_MAX_LENGTH = 2_000
# Each repeat time of a routine is one scheduler job.
MAX_ROUTINE_CRONS = 24

# An avatar ships with the app (a path under /public), is one of our uploads (a
# path or full address of this site or, with a single bucket, an https URL) or is
# kept on another site, over https. Anything else — notably data:, javascript:,
# plaintext http: on another site and any other address of this one — is refused.
# Backslashes and tab/CR/LF are refused outright: browsers strip the control
# characters and treat "\" as "/" for special schemes, so "/\evil.example/a.png"
# would resolve to a third-party origin despite looking site-relative.
_AVATAR_URL_FORBIDDEN_CHARS = ("\\", "\t", "\r", "\n")
_NOT_A_PICTURE = "Avatar URL must be one of this site's pictures"
_NOT_AN_ADDRESS = "Avatar URL must be an https URL or a relative path"


def validate_avatar_url(value: str | None) -> str | None:
    """Accept a picture this site keeps, or an https URL on another, else reject."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if any(char in stripped for char in _AVATAR_URL_FORBIDDEN_CHARS):
        raise ValueError(
            "Avatar URL must not contain backslashes or control characters"
        )
    if stripped.startswith("//"):
        raise ValueError("Avatar URL must not be protocol-relative")
    if stripped.startswith("/"):
        if not is_known_picture(stripped):
            raise ValueError(_NOT_A_PICTURE)
        return stripped
    parsed = urlsplit(stripped)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError(_NOT_AN_ADDRESS)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Avatar URL must not contain a username or password")
    if is_own_host(parsed.hostname):
        if not is_known_picture(stripped):
            raise ValueError(_NOT_A_PICTURE)
        return stripped
    if parsed.scheme != "https":
        raise ValueError(_NOT_AN_ADDRESS)
    return stripped


# The soul strippers run as "before" validators, ahead of the length
# constraints, so a padded value is measured after trimming and a blank one
# fails with the field's own message. Non-str input passes through untouched
# for Pydantic to reject with its type error.
def _strip_required_soul_field(value: object) -> object:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        raise ValueError("Field must not be blank")
    return stripped


def _strip_optional_soul_field(value: object) -> object:
    return value.strip() if isinstance(value, str) else value


class VoiceSample(BaseModel):
    """A short writing sample in a persona's own voice, offered as a pick in
    the hire or raise flow. The first sample is choice "a", the second choice
    "b"."""

    label: str
    text: str


ExpertWorkflowChainKind = Literal[
    "integration", "input", "output", "trigger", "agent", "ai", "mcp", "human"
]


class ExpertWorkflowChainItem(BaseModel):
    """One step in the workflow card's summary chain: a provider logo for
    integration blocks, or a kind the frontend maps to an icon."""

    kind: ExpertWorkflowChainKind
    provider: str | None = None


class ExpertWorkflowRef(BaseModel):
    id: str
    store_listing_version_id: str | None
    library_agent_id: str | None
    graph_id: str | None
    name: str | None
    description: str | None
    # Roster cadence + the schedule created from it at install time.
    # A cron with a null schedule_id means the schedule could not be
    # created yet (e.g. missing credentials) — the workflow needs setup.
    schedule_cron: str | None = None
    schedule_id: str | None = None
    # Up to three of the graph's most-used blocks, integrations first.
    chain: list[ExpertWorkflowChainItem] = Field(default_factory=list)
    # Every integration the graph needs credentials for — NOT the chain's
    # providers, which the three-item display cut can drop one of.
    integration_providers: list[str] = Field(default_factory=list)
    integration_scopes: dict[str, list[str]] | None = Field(
        default=None,
        description="By provider, what a sign-in there has to allow for every step of "
        "the workflow and of the workflows it runs. A provider is left out when any "
        "connection to it will do. Null when it wasn't read, which says nothing about "
        "what is needed: only a team's experts have it.",
    )


# The version the expert has, against the one that was asked for.
AlreadyThere = Literal["this_version", "older_version", "newer_version"]


class InstalledExpertWorkflow(ExpertWorkflowRef):
    already_there: AlreadyThere | None = Field(
        description="The expert had this workflow already, and nothing was added: this "
        "is the one it has, in the version that was asked for, an older or a newer one. "
        "Its update in the library moves the expert to another version.",
    )


class ExpertWorkflowLabel(BaseModel):
    """What names an installed workflow on an approval card."""

    expert_id: str
    name: str | None


class ExpertIdentity(BaseModel):
    id: str
    name: str
    avatar_url: str | None
    color: str | None = None
    role: str
    job_title: str | None = None
    is_archived: bool
    # The approval mode a new web chat with this expert starts on.
    autopilot_mode: AutopilotMode | None = None
    # When the expert joined the team: the sidebar lists a new expert before
    # their first chat. ``None`` only where a caller builds the identity by
    # hand without it.
    created_at: datetime | None = None

    @field_validator("avatar_url")
    @classmethod
    def resolve_avatar(cls, value: str | None) -> str | None:
        return resolve_avatar_url(value)


class ExpertSetupItem(BaseModel):
    """One thing standing between a scheduled workflow and its schedule.

    Rendered on the Team page as a row with a single fix. ``connect``: the
    user has no credential for any of ``providers``. ``allow``: they have one
    (``credential_id``) that this expert may not use yet. ``inputs``: the
    workflow needs the values in ``missing_inputs`` before it can run
    unattended. ``workflow``: nothing is missing, so the schedule needs
    creating from the workflow.
    """

    expert_id: str
    expert_name: str
    expert_avatar_url: str | None
    workflow_id: str
    workflow_name: str | None
    library_agent_id: str | None
    providers: list[str]
    resolution: Literal["connect", "allow", "inputs", "workflow"]
    credential_id: str | None = None
    # Titles of the graph inputs a scheduled run cannot supply; only set on
    # an ``inputs`` item.
    missing_inputs: list[str] = Field(default_factory=list)

    @field_validator("expert_avatar_url")
    @classmethod
    def resolve_avatar(cls, value: str | None) -> str | None:
        return resolve_avatar_url(value)


class ExpertCredentialRef(BaseModel):
    """One integration credential an expert is allowed to use.

    ``title``/``type`` are read from the owner's live credential rather than
    stored on the grant, so a renamed credential renames everywhere at once.
    """

    credential_id: str
    provider: str
    title: str
    type: str
    service: str = ""
    service_name: str | None = None
    service_icon: str | None = None


EXPERT_DAY_ONE_MAX_ITEMS = 3


class ExpertDayOneItem(BaseModel):
    """One row of a template profile's "What {name} sets up on day one",
    written by the template's creator rather than derived from its workflows."""

    title: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=240)
    timing: str = Field(default="", max_length=40)

    @field_validator("title", mode="before")
    @classmethod
    def strip_title(cls, value: object) -> object:
        return _strip_required_soul_field(value)

    @field_validator("description", "timing", mode="before")
    @classmethod
    def strip_optional_fields(cls, value: object) -> object:
        return _strip_optional_soul_field(value)


_DAY_ONE_ITEMS: TypeAdapter[list[ExpertDayOneItem]] = TypeAdapter(
    Annotated[list[ExpertDayOneItem], Field(max_length=EXPERT_DAY_ONE_MAX_ITEMS)]
)


class ExpertRoutine(BaseModel):
    user_id: str | None = None
    organization_id: str | None = None
    team_id: str | None = None
    """Standing work done unattended, as the API and the fire path see it.

    A template's row is a proposal; a hire's row is that proposal until
    somebody switches it on. A row the owner dictated is neither — it is
    already theirs.
    """

    id: str
    # None when this is the account's own standing work rather than an
    # expert's: Otto is the default assistant, not a row in Expert.
    expert_id: str | None = None
    # Roster/shared slug; None when this one was authored in conversation.
    key: str | None = None
    title: str
    prompt: str
    # Exactly one of ``crons`` and ``run_at`` is set.
    crons: list[str] = []
    run_at: datetime | None = None
    # What must be asked before this can run. Non-empty on a proposal nobody
    # has answered yet, and answering them is what makes it runnable.
    asks: list[str] = []
    session_mode: str = "THREAD"
    session_id: str | None = None
    # "TEMPLATE" (someone else wrote the prompt) or "OWNER" (the owner did).
    # What the fire-time turn may reach hangs off this.
    source: str = "TEMPLATE"
    enabled: bool = False
    # True once the owner resolved the proposal, after which no roster edit
    # touches this row again.
    customized: bool = False
    # Whether this routine's turns may reach the owner's connected services.
    # Always False on anything a template shipped.
    grants_credentials: bool = False
    # ``{provider: pin}``: the account each of its turns runs on where the
    # owner has several, chosen in the chat that set it up (SECRT-2804).
    credential_pins: CredentialPins = {}
    # The jobs it runs on now; any other job naming it is a leftover, which the
    # fire path removes. None when a server from before this field answered.
    schedule_ids: list[str] | None = None

    @property
    def recurring(self) -> bool:
        return bool(self.crons)


ExpertSetupStatus = Literal["installing", "ready", "failed"]


class Expert(BaseModel):
    id: str
    name: str
    avatar_url: str | None
    # Accent color token chosen while raising; "" when unset.
    color: str = ""
    role: str
    job_title: str | None = None
    tagline: str | None
    bio: str | None
    skills: list[str]
    # Canonical marketplace categories the roster is filtered by.
    categories: list[str] = []
    identity: str
    voice_preferences: str
    # Populated only on roster templates so the hire flow can offer a voice
    # pick; always empty on hired copies, which persist the user's plain-text
    # choice in voice_preferences instead.
    voice_samples: list[VoiceSample] = []
    # Roster templates only; a hire does not copy it.
    day_one: list[ExpertDayOneItem] = Field(
        default=[], max_length=EXPERT_DAY_ONE_MAX_ITEMS
    )
    boundaries: str
    protected_soul_rules: list[str]
    is_template: bool
    # Roster templates only (``experts.visibility``): a draft is shown only to
    # staff, and an access flag only to the users that PostHog flag is on for.
    is_draft: bool = False
    access_flag: str | None = None
    source_template_id: str | None
    is_archived: bool
    workflows: list[ExpertWorkflowRef]
    credential_count: int = 0
    # Distinct providers behind credential_count, first-seen order, for the
    # /team card's logos.
    credential_providers: list[str] = []
    # Latest expert-attributed execution, for the /team card's status line.
    last_run_at: datetime | None = None
    last_run_status: str | None = None
    # Weekly credit guardrail: effective budget (expert's own or the
    # platform default; None = guardrail disabled), current-week spend,
    # and the pause flag set on budget breach or archive.
    weekly_budget: int | None = None
    weekly_spend: int = 0
    # Optional shorter caps (None = no limit) with their current-window
    # spend, and when each window next starts from zero on its own.
    daily_budget: int | None = None
    daily_spend: int = 0
    daily_resets_at: datetime | None = None
    five_hour_budget: int | None = None
    five_hour_spend: int = 0
    five_hour_resets_at: datetime | None = None
    schedules_paused_at: datetime | None = None
    # Set while the owner has paused nightly skill learning for this expert.
    # Existing skills stay usable; only future automated learning stops.
    learning_paused_at: datetime | None = None
    # Approval mode every new web chat with this expert starts on; None =
    # platform default. Hire-only, never set on templates.
    autopilot_mode: AutopilotMode | None = None
    # Owner-scoped grouping. None = ungrouped ("unpodded").
    pod_id: str | None = None
    organization_id: str | None = None
    team_id: str | None = None
    # A hire's workflows, skills and routines land after it is returned.
    setup_status: ExpertSetupStatus = "ready"
    # What setup could not install; re-hiring the template retries it.
    setup_failures: list[str] = []

    @field_validator("avatar_url")
    @classmethod
    def resolve_avatar(cls, value: str | None) -> str | None:
        return resolve_avatar_url(value)


class ExpertBundledSkill(BaseModel):
    """A live Skills Hub listing a roster template comes with."""

    id: str
    slug: str
    title: str
    description: str


class ExpertTemplate(Expert):
    """A roster template as the marketplace shows it."""

    # What a hire gets installed, in roster order; a template's `skills` is unused.
    bundled_skills: list[ExpertBundledSkill] = Field(default_factory=list)


class CheckedExpert(BaseModel):
    """An owner's active PRIVATE expert, with the owner's personal
    organization and team that the expert's work belongs to.

    Only the expert's own columns are loaded. Roster enrichments such as
    workflows, credential counts/providers, latest run and weekly spend
    retain their model defaults; those values are not authoritative. Use
    the roster's get_expert or list_experts paths when those fields are needed.
    """

    # The expert's own columns only: no workflows, latest run or spend.
    expert: Expert
    organization_id: str
    team_id: str | None


# Membership is deliberately not embedded: clients already hold the expert
# list and each Expert carries `pod_id`, so the roster groups client-side.
class ExpertPod(BaseModel):
    """A named group of hired experts, scoped to the owner."""

    id: str
    name: str
    created_at: datetime


# How an expert run was started: from a cron preset, a webhook preset, or
# by hand (including from chat).
ExpertRunSource = Literal["scheduled", "trigger", "manual"]


class ExpertRun(BaseModel):
    """One expert-attributed execution, for the /team Work surface."""

    execution_id: str
    graph_id: str
    agent_name: str
    library_agent_id: str | None
    status: ExpertRunStatus
    output_type: OutputType
    # Which output pin was classified, so the viewer opens exactly that value.
    output_key: str | None
    needs_review: bool
    source: ExpertRunSource = "manual"
    started_at: datetime | None
    ended_at: datetime | None
    link: str | None
    organization_id: str | None = None
    team_id: str | None = None


class ExpertActivityDay(BaseModel):
    """One calendar day, in the owner's timezone, of expert activity."""

    day: date
    sessions: int
    runs: int


class ExpertActivity(BaseModel):
    """Daily chat-session and run counts behind the at-a-glance activity graph.

    ``days`` is zero-filled, oldest first, and ends on the owner's today.
    """

    timezone: str
    days: list[ExpertActivityDay]


class ExpertDetachPreview(BaseModel):
    """What archiving the expert would pause — drives the confirm dialog."""

    schedule_names: list[str]
    trigger_names: list[str]


class HireResult(BaseModel):
    expert: Expert
    # False when the expert was already on the team and nothing changed. Kept
    # out of the response, which stays the expert.
    _joined: bool = PrivateAttr(default=True)

    @classmethod
    def of(cls, expert: Expert, joined: bool) -> "HireResult":
        result = cls(expert=expert)
        result._joined = joined
        return result

    @property
    def joined(self) -> bool:
        return self._joined


# Where a hire was made, for the ``expert_hired`` analytics event.
HireSurface = Literal["onboarding", "expert_page", "copilot"]
# What made it, when that is more than a person picking one expert: "plan" is
# the onboarding plan's team hired once the trial starts.
HireVia = Literal["plan"]


RaiseAttachmentKind = Literal["workflow", "skill"]
RaiseAttachmentSource = Literal["marketplace", "library"]
RaiseAttachmentFailureReason = Literal["unavailable", "installation_failed"]
MAX_RAISE_ATTACHMENTS = 20
WEEKLY_BUDGET_MAX_CREDITS = 1_000_000


class RaiseAttachment(BaseModel):
    """One workflow or skill to attach while raising an expert.

    ``id`` is a store listing version UUID (marketplace workflow), a library
    agent UUID (library workflow), or a skill slug — the caller's own skill
    for ``library``, a Hub :class:`SkillListing` slug for ``marketplace``.
    Either skill slug ends up on ``Expert.skills``.
    """

    kind: RaiseAttachmentKind
    source: RaiseAttachmentSource
    id: str = Field(min_length=1, max_length=100)

    # "before" so the length bounds apply to the trimmed id: a padded but
    # in-range id is accepted, and a whitespace-only one fails with the
    # message below instead of the generic min_length error.
    @field_validator("id", mode="before")
    @classmethod
    def strip_id(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if not stripped:
            raise ValueError("Attachment id must not be blank")
        return stripped


class RaiseAttachmentFailure(BaseModel):
    kind: RaiseAttachmentKind
    source: RaiseAttachmentSource
    id: str
    reason: RaiseAttachmentFailureReason


def strip_expert_name(value: object) -> object:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        raise ValueError("Name must not be blank")
    return stripped


class RaisedExpertProfile(BaseModel):
    """What someone types to raise a blank expert."""

    name: str = Field(min_length=1, max_length=100)
    role: str | None = Field(default=None, max_length=100)
    job_title: str | None = Field(default=None, max_length=100)
    avatar_url: str | None = Field(
        default=None, max_length=EXPERT_AVATAR_URL_MAX_LENGTH
    )
    # Opaque design token (e.g. "sky-300"); the client maps it to a palette.
    color: str | None = Field(default=None, max_length=EXPERT_COLOR_MAX_LENGTH)
    voice_preferences: str | None = Field(default=None, max_length=4_000)
    # Free-text "about them" answer from the raise flow; becomes the identity.
    about: str | None = Field(default=None, max_length=EXPERT_IDENTITY_MAX_LENGTH)
    # Credits (100 = $1). Omitted/null keeps the platform default at read time.
    weekly_budget: int | None = Field(default=None, ge=0, le=WEEKLY_BUDGET_MAX_CREDITS)

    # "before" so the length bounds apply to the trimmed name and a blank one
    # fails with the message below rather than the generic min_length error.
    @field_validator("name", mode="before")
    @classmethod
    def strip_name(cls, value: object) -> object:
        return strip_expert_name(value)

    @field_validator("avatar_url")
    @classmethod
    def check_avatar_url(cls, value: str | None) -> str | None:
        return validate_avatar_url(value)

    @field_validator("job_title", "color", "about", mode="before")
    @classmethod
    def strip_optional_text(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        return value.strip() or None


class RaiseResult(BaseModel):
    """Result of raising a blank expert.

    Attachments are validated before the expert row is created. A later
    install failure is non-fatal and listed in ``failed_attachments`` so
    the client can surface partial success.
    """

    expert: Expert
    failed_attachments: list[RaiseAttachmentFailure] = []


class ExpertSkillsUpdate(BaseModel):
    """Skills to attach to an expert and skills to remove from it. Names new
    to the expert must be library skills (default or uploaded); names already
    on the expert are kept as-is so marketplace skills survive a round-trip.

    Only names listed in ``remove`` are removed. A skill the expert carries
    that appears in neither list is left alone, so a client holding a stale
    list can never delete a skill it has not seen (the expert can distil new
    ones at any time).

    A normalized name must not appear in both ``skills`` and ``remove``;
    such a request is rejected with a validation error. A marketplace listing
    whose name matches a ``remove`` entry is rejected with a 400."""

    skills: list[str] = Field(default_factory=list, max_length=MAX_SKILLS_PER_EXPERT)
    remove: list[str] = Field(default_factory=list, max_length=MAX_SKILLS_PER_EXPERT)
    # Store listing versions to attach as marketplace skills; each resolves
    # to the listing's public name, the same way the raise flow records them.
    marketplace_listing_ids: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def reject_names_both_kept_and_removed(self) -> "ExpertSkillsUpdate":
        # The same key update_skills removes by, so a name cannot pass this
        # check as "different" and then match a removal on spelling alone.
        both = {skill_name_key(n) for n in self.skills} & {
            skill_name_key(n) for n in self.remove
        }
        if both:
            raise ValueError(
                f"Skills cannot be both added and removed: {', '.join(sorted(both))}"
            )
        return self

    @field_validator("skills", "remove", mode="before")
    @classmethod
    def strip_and_dedupe(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        seen: set[str] = set()
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                return value
            name = item.strip()
            if not name or len(name) > 100:
                raise ValueError("Skill names must be 1-100 characters")
            # Same key the overlap check and update_skills use, so
            # "Deep Research" and "deep_research" count as one skill.
            key = skill_name_key(name)
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(name)
        return cleaned


class ExpertSoulUpdate(BaseModel):
    name: str = Field(min_length=1, max_length=EXPERT_NAME_MAX_LENGTH)
    identity: str = Field(min_length=1, max_length=EXPERT_IDENTITY_MAX_LENGTH)
    voice_preferences: str = Field(max_length=_EXPERT_SOUL_TEXT_MAX_LENGTH)
    boundaries: str = Field(max_length=_EXPERT_SOUL_TEXT_MAX_LENGTH)

    @field_validator("name", "identity", mode="before")
    @classmethod
    def strip_required_fields(cls, value: object) -> object:
        return _strip_required_soul_field(value)

    @field_validator("voice_preferences", "boundaries", mode="before")
    @classmethod
    def strip_optional_fields(cls, value: object) -> object:
        return _strip_optional_soul_field(value)


class ExpertBudgetUpdate(BaseModel):
    """Set an expert's spend caps in credits (100 = $1).

    Only the fields in the request change; omitted ones keep their value.
    ``weekly_budget``: ``None`` falls back to the platform default, ``0``
    disables the cap. ``daily_budget`` and ``five_hour_budget`` are optional
    extra caps: ``None`` or ``0`` removes them.
    """

    weekly_budget: int | None = Field(default=None, ge=0, le=WEEKLY_BUDGET_MAX_CREDITS)
    daily_budget: int | None = Field(default=None, ge=0, le=WEEKLY_BUDGET_MAX_CREDITS)
    five_hour_budget: int | None = Field(
        default=None, ge=0, le=WEEKLY_BUDGET_MAX_CREDITS
    )


class ExpertBudgetReset(BaseModel):
    """Restart one spend window's counter. Billing is unaffected."""

    window: Literal["week", "day", "fivehour"]


class ExpertModeUpdate(BaseModel):
    """Set the approval mode new web chats with an expert start on.

    ``None`` clears it back to the platform default. The field is required,
    so an empty body cannot clear it by accident.
    """

    autopilot_mode: AutopilotMode | None


class ExpertAvatarUpdate(BaseModel):
    """Swap an expert's picture. ``None`` clears it back to the generated marble."""

    avatar_url: str | None = Field(
        default=None, max_length=EXPERT_AVATAR_URL_MAX_LENGTH
    )

    @field_validator("avatar_url")
    @classmethod
    def check_avatar_url(cls, value: str | None) -> str | None:
        return validate_avatar_url(value)


class ExpertSoulFieldsPatch(BaseModel):
    """Partial Soul edit: only supplied fields are validated and written.

    Mirrors ``ExpertSoulUpdate``'s per-field rules (lengths, blank handling)
    but leaves ``None`` fields untouched so disjoint concurrent edits cannot
    clobber each other.
    """

    identity: str | None = Field(
        default=None, min_length=1, max_length=EXPERT_IDENTITY_MAX_LENGTH
    )
    voice_preferences: str | None = Field(
        default=None, max_length=_EXPERT_SOUL_TEXT_MAX_LENGTH
    )
    boundaries: str | None = Field(
        default=None, max_length=_EXPERT_SOUL_TEXT_MAX_LENGTH
    )

    @field_validator("identity", mode="before")
    @classmethod
    def strip_required_fields(cls, value: object) -> object:
        return _strip_required_soul_field(value)

    @field_validator("voice_preferences", "boundaries", mode="before")
    @classmethod
    def strip_optional_fields(cls, value: object) -> object:
        return _strip_optional_soul_field(value)


def encode_voice_preferences(description: str, samples: list[VoiceSample]) -> str:
    """Serialize a roster template's voice into the voicePreferences column: a
    plain-text description plus the writing samples the hire flow offers.

    Only template rows carry this JSON envelope. Hired copies persist the
    user's plain-text pick (or the template's description on skip), so the
    prompt builder never renders raw JSON into ``<voice_preferences>``.
    """
    return json.dumps(
        {
            "description": description,
            "samples": [sample.model_dump() for sample in samples],
        }
    )


def decode_voice_preferences(raw: str) -> tuple[str, list[VoiceSample]]:
    """Inverse of ``encode_voice_preferences``.

    Templates carry the JSON envelope; hired copies carry a plain string,
    which round-trips back unchanged with no samples. Once a value identifies
    itself as the template envelope, malformed fields degrade to safe empty
    values so serialized JSON can never leak into an expert's prompt.
    """
    if not raw:
        return "", []
    try:
        envelope = json.loads(raw)
    except (ValueError, TypeError):
        return raw, []
    if not isinstance(envelope, dict) or "samples" not in envelope:
        return raw, []
    description = envelope.get("description")
    envelope_samples = envelope.get("samples")
    if not isinstance(description, str) or not isinstance(envelope_samples, list):
        return "", []
    samples: list[VoiceSample] = []
    for item in envelope_samples:
        if not isinstance(item, dict):
            continue
        try:
            samples.append(VoiceSample.model_validate(item))
        except ValidationError:
            continue
    return description, samples


def encode_day_one(items: list[ExpertDayOneItem]) -> list[dict[str, str]]:
    """Validate a template's day-one rows, cap included, into ``dayOne`` JSON."""
    return _DAY_ONE_ITEMS.dump_python(_DAY_ONE_ITEMS.validate_python(items))


def decode_day_one(raw: object) -> list[ExpertDayOneItem]:
    """Inverse of ``encode_day_one``. A malformed column hides the section
    instead of failing every templates read."""
    try:
        return _DAY_ONE_ITEMS.validate_python(raw or [])
    except ValidationError:
        return []
