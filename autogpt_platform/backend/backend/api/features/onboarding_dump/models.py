"""Request / response models for the onboarding brain dump."""

from datetime import datetime
from typing import Annotated, Literal

from prisma.enums import BrainDumpInputMode, BrainDumpStatus
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StringConstraints,
    ValidationError,
    model_serializer,
)

from backend.copilot.onboarding_interview_details import InterviewDetails

# ``recording_id`` is concatenated into a cloud-storage object key and a
# Redis key, so anything with a path or namespace separator in it would
# let a caller reach outside their own prefix. The client sends a
# ``crypto.randomUUID()``; this is the server refusing everything else.
RECORDING_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"

# The takes the server makes itself, an interview's and a voice call's, are
# named this and the interview's id. A client never names a take so.
INTERVIEW_RECORDING_PREFIX = "interview-"


def clients_recording_id(recording_id: str) -> str:
    """*recording_id*, when it is a take a client may name: none named as
    the server names its own takes."""
    if recording_id.startswith(INTERVIEW_RECORDING_PREFIX):
        raise ValueError("recording_id names a take only the server makes")
    return recording_id


RecordingId = Annotated[
    str,
    StringConstraints(pattern=RECORDING_ID_PATTERN),
    AfterValidator(clients_recording_id),
]

# A 3s MediaRecorder timeslice of webm/opus voice is ~10 KB; 2 MB per part
# leaves three orders of magnitude of headroom while still rejecting a
# client that tries to stream a movie through the endpoint.
MAX_PART_BYTES = 2 * 1024 * 1024

# The kinds of too-short take Otto has a fixed first line for on the
# not-enough screen (``otto_reply`` picks one; the lines are in the
# frontend's ``insufficient-copy.ts``).
OttoReplyKind = Literal[
    "mic_check",
    "greeting",
    "unsure",
    "reluctant",
    "what_to_say",
    "wants_to_skip",
    "about_otto",
    "busy",
    "annoyed",
    "some_work",
    "garbled",
    "test",
    "other",
]

# ~30 min of webm/opus voice is ~6 MB. 50 MB is the cumulative ceiling for
# one recording — generous enough that no honest dump ever hits it.
MAX_RECORDING_BYTES = 50 * 1024 * 1024

# Both buffer hashes are keyed by part index, so this bounds the fields one
# recording can hold: 4h at the client's 3s timeslice, 8x its 30-min hard stop.
MAX_PARTS = 4_800

# Typed fallback. Copilot's own message ceiling is 64,000 chars; the typed
# composer is a paragraph or two, so cap well below that.
MAX_TYPED_CHARS = 20_000

# What the person may change on an interview's ending screen.
MAX_CORRECTION_CHARS = 2_000

# How many times the person may correct their interview's take from its
# profile, each a run of the plan-building pipeline.
MAX_TAKE_CORRECTIONS = 3

# How long one of the profile's rows the person confirmed may be.
MAX_PROFILE_ROW_CHARS = 300

# A voice call's id, as the start route mints it (``voice_relay.tokens``).
VOICE_CALL_ID_PATTERN = r"^[0-9a-f]{32}$"

# The client stops recording at 30 minutes, and this number is not just
# metadata: an unmuxed MediaRecorder stream carries no container duration,
# so it becomes the loop bound in ``transcription.split_audio`` — one
# ffmpeg run and one billed STT call per 10 minutes of it. Four hours
# leaves room for clock skew and a paused-and-resumed take while keeping
# a hostile value from turning a 10 KB upload into six figures of both.
MAX_DURATION_SECS = 4 * 60 * 60

ALLOWED_AUDIO_MIME_TYPES = frozenset(
    {
        "audio/webm",
        "audio/mp4",
        "audio/mpeg",
        "audio/wav",
        "audio/x-wav",
        "audio/ogg",
    }
)

# Stored recordings are named ``brain-dump-{recording_id}.{ext}``. The
# retention sweep finds them in the bucket by this name, so the two must
# stay in step.
RECORDING_FILENAME_PREFIX = "brain-dump-"
AUDIO_FILE_EXTENSIONS = {
    "audio/webm": "webm",
    "audio/mp4": "m4a",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/ogg": "ogg",
}


class UploadPartResponse(BaseModel):
    recording_id: str
    part_index: int
    received_bytes: int
    total_bytes: int


class FinalizeRequest(BaseModel):
    """Finalize one take.

    ``text`` is the typed fallback: when set, no audio is expected and the
    dump is stored with ``input_mode=typed``. ``input_mode=skipped``
    records the deliberate skip so Path B can be chosen server-side.
    """

    recording_id: RecordingId
    input_mode: BrainDumpInputMode = BrainDumpInputMode.voice
    duration_secs: float | None = Field(default=None, ge=0, le=MAX_DURATION_SECS)
    mime_type: str | None = None
    text: str | None = Field(default=None, max_length=MAX_TYPED_CHARS)


class FinalizeResponse(BaseModel):
    status: BrainDumpStatus
    input_mode: BrainDumpInputMode
    transcript_preview: str | None = None
    """The transcript's start, on success and on an ``insufficient_content``
    reject; never on ``no_usable_speech``."""
    otto_reply_kind: OttoReplyKind | None = None
    """Which of Otto's fixed first lines fits what was said, on an
    ``insufficient_content`` reject. ``None`` and ``"other"`` get the default."""
    error_code: str | None = None
    error_reason: str | None = None
    """What decided a quality-gate rejection (``quality.QualityRejection``)."""
    transcript_words: int | None = None
    """The judged words' length as the gate counts words, accepted or rejected;
    None where no words were judged."""


class DumpStatusResponse(BaseModel):
    status: BrainDumpStatus | None = None
    input_mode: BrainDumpInputMode | None = None
    error_code: str | None = None
    has_audio: bool = False
    greeting_ready: bool = False
    """True once the copilot greeting is stored and ready to render — the
    onboarding loading screen holds the user until this flips (or the
    pipeline terminally fails)."""


MAX_IDEA_GETS = 4


class IdeaGet(BaseModel):
    """One thing the customer will get from an idea's task: a short label and
    what it is ("Who churned", "accounts that cancelled, with their plan"),
    never a number or a sample value."""

    label: str
    detail: str


def _stored_ask(value: object) -> str | None:
    """A stored ask, or None when the row has none or it is not text."""
    return value if isinstance(value, str) and value.strip() else None


def _stored_gets(value: object) -> list[IdeaGet]:
    """The stored lines that read as lines, at most ``MAX_IDEA_GETS``: a line
    that does not is dropped, never the row it is on."""
    if not isinstance(value, list):
        return []
    return [get for item in value if (get := _stored_get(item))][:MAX_IDEA_GETS]


def _stored_get(item: object) -> IdeaGet | None:
    try:
        return IdeaGet.model_validate(item)
    except ValidationError:
        return None


class SuggestedPrompt(BaseModel):
    """One pickable prompt under the greeting.

    ``title`` is the short line the user sees; ``prompt`` is the full
    message that gets sent when they pick it. ``icon`` is a Phosphor icon
    slug from ``intro.PROMPT_ICONS`` — the frontend maps it to the actual
    icon component and falls back to a sparkle for anything unknown.
    """

    title: str
    prompt: str
    icon: str = "sparkle"
    expert_template_id: str | None = None
    """The roster template whose expert takes this task; null means Otto
    does it himself. Always a member of the plan's team (``plan.cap_team``)."""
    why: str | None = None
    """One short clause naming what the user said this task fixes, at most
    ``MAX_WHY_CHARS``; null when they said nothing it ties to."""
    expert_name: str | None = None
    """The owner's name when the plan was written, so a task whose expert has
    since left the team can still say whose it was; null for Otto's."""
    ask: Annotated[str | None, BeforeValidator(_stored_ask)] = None
    """The finished question offering this task on Home, written once the
    plan lands while tasks are on (``idea_asks``); null for any other idea."""
    gets: Annotated[list[IdeaGet], BeforeValidator(_stored_gets)] = []
    """What the customer will get from it, written with ``ask``."""

    # No return annotation, on purpose: one would replace the JSON schema
    # the OpenAPI document and the frontend's types read. Without words, a
    # row is stored and served exactly as it was before they existed.
    @model_serializer(mode="wrap")
    def _without_empty_words(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if self.ask is None:
            data.pop("ask", None)
        if not self.gets:
            data.pop("gets", None)
        return data


MAX_WHY_CHARS = 60

SuggestedTaskState = Literal["open", "sent", "dismissed"]


class SuggestedTask(SuggestedPrompt):
    """One row of the Home checklist: a suggested prompt and what became of it.

    Stored inside ``OnboardingBrainDump.suggestedPrompts``; a row written
    before states existed reads as ``open``, with its list index as ``id``,
    and one written before owners existed reads as Otto's.
    """

    id: str
    state: SuggestedTaskState = "open"
    session_id: str | None = None
    """The chat a ``sent`` row started."""
    updated_at: datetime | None = None
    expert_id: str | None = None
    """The user's active hire of ``expert_template_id``, filled at read time
    and never stored: null while that expert is not hired, once it is
    archived, and for Otto's tasks."""


class SuggestedTasksResponse(BaseModel):
    """The user's suggested first tasks, every state included.

    ``stored`` is false when the user has no list of their own and these
    are the generic starters: the greeting shows them, the regular Home
    page does not, until a state change stores them.
    """

    tasks: list[SuggestedTask] = []
    stored: bool = False


class SuggestedTasksUpdate(BaseModel):
    task_ids: list[str] = Field(min_length=1, max_length=20)
    state: SuggestedTaskState
    """``open`` is Undo: a hidden row goes back to where it was, which is
    ``sent`` for one that had started a chat."""
    session_id: str | None = Field(default=None, max_length=64)


class RecommendedExpert(BaseModel):
    """One roster template Otto suggests hiring first.

    ``template_id`` is always a live template — the model only ever picks
    ids off the roster it was shown, and anything else is dropped before
    storage. ``name``/``role``/``avatar_url`` are copied from that
    template server-side rather than trusted from the model, so a card
    can never introduce an expert who does not exist.
    """

    template_id: str
    name: str
    role: str
    avatar_url: str | None = None
    reason: str = ""
    workflow_names: list[str] = []


class RaiseSuggestion(BaseModel):
    """The "raise your own" door, prefilled for a gap the roster can't fill.

    ``role`` is one of the ``/raise`` wizard's role ids so the link can
    seed the draft; a suggestion naming anything else is dropped.
    """

    role: str
    reason: str = ""


class ExpertRecommendations(BaseModel):
    """The team Otto proposes after the dump.

    ``source`` says where it came from: "llm" for a real read of the
    transcript, "fallback" for the deterministic role/pain-point mapping,
    and "disabled" for a run where the feature flag was off (recorded so
    the reader can tell it apart from a job that never finished).
    """

    diagnosis: str = ""
    experts: list[RecommendedExpert] = []
    raise_suggestion: RaiseSuggestion | None = None
    source: Literal["llm", "fallback", "disabled"] = "fallback"


class RecommendedExpertsResponse(BaseModel):
    """The team section's content, polled by the onboarding loading screen.

    ``ready`` is false only while the background job is still running.
    ``team`` is null when the feature is off — a team with no experts is
    a real answer, so the client cannot use emptiness to tell them apart.
    """

    ready: bool
    team: ExpertRecommendations | None = None


class IntroCardResponse(BaseModel):
    """Content for the copilot home's onboarding greeting.

    ``path`` is "A" when we have something to reflect back and "B" when
    the greeting's job is to invite a recording instead. ``greeting_done``
    is the server-side "already seen it" flag — when true the client
    shows nothing and caches the fact locally.
    """

    path: str
    greeting: str
    prompts: list[SuggestedPrompt] = []
    greeting_done: bool = False
    greeting_pending: bool = False
    """True while the greeting is still being written. Both this state and
    "there is no greeting" carry an empty ``greeting``, so the client needs
    this flag to tell them apart and know whether to keep polling."""
    transcript: str | None = None
    """The full transcript of the recorded dump, so the greeting page can
    offer a copy button. Only present on Path A while the greeting is
    still showing."""
    team: ExpertRecommendations | None = None
    """The experts to hire first, with the "raise your own" door beside
    them. Null when the feature is off, and while ``team_pending``."""
    team_pending: bool = False
    """True while the team is still being assembled — the client keeps
    polling ``/recommended-experts`` rather than rendering an empty
    section over a team that is seconds away."""


RecommendedProviderSource = Literal["conversation", "inbox"]
DETECTED_TOOL_SLUG_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"


class RecommendedProvider(BaseModel):
    """One provider recommended for the "Connect your tools" experience.

    ``provider`` is either a native registry id or a hosted MCP catalog entry
    name (e.g. ``mcp_sentry``); ``reason`` is the one-liner shown under it;
    ``source`` distinguishes interview/transcript picks from inbox-detected
    tools so the UI can rank conversation picks first and show additional
    inbox tools as compact secondary chips.
    """

    provider: str
    reason: str = ""
    source: RecommendedProviderSource = "conversation"


class RecommendedProvidersResponse(BaseModel):
    """Recommendations for the "Connect your tools" panel.

    ``ready`` is false while the background job is still running — the
    client keeps polling. Once true, ``providers`` is the final answer,
    empty included ("nothing worth recommending" is a real result).
    """

    ready: bool
    providers: list[RecommendedProvider] = []


class DetectedToolView(BaseModel):
    """One inbox-detected tool surfaced in onboarding UI (PII-free)."""

    slug: str
    display_name: str
    provider_id: str | None = None
    is_mcp: bool = False
    oauth_ready: bool = False
    category: str
    confidence: Literal["high", "medium"]


class DetectedToolsResponse(BaseModel):
    """Current non-dismissed inbox-detected tools for onboarding UI."""

    ready: bool
    mail_provider: Literal["google", "microsoft", "both"] | None = None
    tools: list[DetectedToolView] = []


class DismissDetectedToolResponse(BaseModel):
    dismissed: bool
    slug: str


class GreetingDoneResponse(BaseModel):
    greeting_done: bool


class InterviewStartResponse(BaseModel):
    """The person's onboarding interview, open on the onboarding step."""

    session_id: str
    """The interview's chat session; each person has one."""
    turn_id: str | None = None
    """Otto's first turn, when this call started it. None when there was
    nothing to start: the client then reads the session, which resumes any
    turn still running in it."""
    stage: str | None = None
    """``ChatSessionMetadata.onboarding_interview_stage``; None while Otto is
    still asking."""


class InterviewStateResponse(BaseModel):
    """The person's onboarding interview as it stands, read without starting
    it, and whether the step may offer them a call."""

    session_id: str | None
    """The interview's chat session; each person has one. None while they
    have not opened it."""
    stage: str | None = None
    """``ChatSessionMetadata.onboarding_interview_stage``; None while Otto is
    still asking."""
    is_over: bool
    """Whether it takes no more turns: closed, handed off, or its replies
    used up, which can be true before ``stage`` says so."""
    voice_available: bool
    """Whether the step may offer a call: voice is on for the person, and
    this deployment can carry one."""
    livekit_url: str | None = None
    """The LiveKit project a call would join, while ``voice_available``: the
    step warms its connection before the person asks for a call. Not a
    secret: the start hands it over anyway."""


class VoiceCallCaps(BaseModel):
    """A voice call's limits. The relay enforces them; the browser shows them."""

    max_call_s: float
    soft_wrap_s: float
    """Otto is told to sum up this long before ``max_call_s``."""
    max_agent_turns: int
    soft_wrap_turns: int
    """Otto is told to sum up this many turns before ``max_agent_turns``."""
    idle_s: float
    """The call ends after this long with nothing heard from the person."""


class VoiceCallRoom(BaseModel):
    """The call's LiveKit room, which carries its audio. The browser joins it
    before it opens the relay's socket, which carries everything else."""

    url: str
    """The LiveKit project's ``wss://`` URL."""
    token: str
    """The browser's token for the call's room, which lets it publish its
    microphone and hear Otto there."""


class VoiceCallStartResponse(BaseModel):
    """A voice call the person can now open on the relay."""

    call_id: str
    relay_url: str
    """The relay's call socket."""
    token: str
    """The socket's first message carries it, ``{"type": "start",
    "token"}``. Good for this one call, within ``expires_in`` seconds."""
    expires_in: int
    room: VoiceCallRoom
    caps: VoiceCallCaps


# A voice call's status, in the order a call moves through them: opening,
# live, over, its transcript of record being made, made, its hand-off
# running, and handed to the onboarding
# pipeline or failed. ``handing_off`` is never stored: the call routes report
# it for a call whose transcript is made and whose hand-off is owed.
VoiceCallStatus = Literal[
    "connecting",
    "live",
    "ended",
    "transcribing",
    "transcribed",
    "handing_off",
    "handed_off",
    "failed",
]

# Who owns the person's interview as far as a voice call goes: the call's
# words took it, or what the person typed after the call superseded them.
VoiceCallInterview = Literal["taken", "superseded"]


def _profile_row(value: object) -> object:
    if isinstance(value, str):
        return value.strip()[:MAX_PROFILE_ROW_CHARS].strip()
    return value


ProfileRowText = Annotated[str | None, BeforeValidator(_profile_row)]


class ConfirmedProfile(BaseModel):
    """The profile's five rows as the person confirmed them on the ending
    screen, each cut to :data:`MAX_PROFILE_ROW_CHARS`: shown back to them,
    and read by the plan's jobs as the person's checked word
    (``plan_context.confirmed_rows``). A row not sent is left out, and a
    key that names no row is dropped."""

    model_config = ConfigDict(extra="ignore")

    work: ProfileRowText = None
    customers: ProfileRowText = None
    team: ProfileRowText = None
    time: ProfileRowText = None
    tools: ProfileRowText = None

    def is_empty(self) -> bool:
        return all(value is None for value in self.model_dump().values())


class VoiceCallStatusResponse(BaseModel):
    """A voice call as it stands."""

    call_id: str
    status: VoiceCallStatus
    """``connecting`` and ``live`` while the call runs; ``ended`` and
    ``transcribing`` while its transcript of record is made. Then
    ``handing_off`` while the onboarding pipeline takes its words;
    ``handed_off`` once the pipeline took the call's words or another take
    beat them (``hand_off`` says which); or ``failed``, with ``hand_off``
    saying why, while the interview stays open."""
    interview: VoiceCallInterview | None = None
    """``taken`` once the call's words took the person's interview, which is
    then over; ``superseded`` once the person typed into their interview
    after the call ended, so the typed interview owns it; None while neither
    has happened. Read before ``end_reason`` and ``status``."""
    end_reason: str | None = None
    """Why the call ended: ``finished`` once Otto said goodbye, the control
    that ended it (``wall_clock``, ``turn_cap``, ``idle``, ``scope``,
    ``spend_cap``, ``user_hangup``, ``superseded``, ``client_gone``,
    ``vendor_error``, ``room_error``, ``server_restart``), or ``crashed`` when
    the server running it stopped."""
    ending: str | None = None
    """The call's ending: ``02-profile-card`` for every call; None on a call
    whose record names none."""
    first_task: str | None = None
    """The first thing the team starts on, as Otto put it when he ended the
    call; None when he did not say."""
    details: InterviewDetails | None = None
    """What the person said, read from the transcript of record for the
    profile card the call ends on; None otherwise."""
    relay_url: str | None = None
    """The relay's call socket, which a tab holding the call's resume ticket
    rejoins it on; set only while the call is live."""
    livekit_url: str | None = None
    """The LiveKit project a tab rejoining the call joins its room on; set
    only while the call is live."""
    hand_off: FinalizeResponse | None = None
    """What the onboarding pipeline answered the call's hand-off, read the
    way the typed interview's finish answer is read; None until it has
    answered."""
    confirmed_profile: ConfirmedProfile | None = None
    """The profile's rows as the person last confirmed them for the call's
    take; None until they confirmed any."""
    corrections_left: int = 0
    """How many more times the person may correct the call's take from its
    profile; 0 for a call whose take is not the interview's."""


class InterviewDetailsResponse(BaseModel):
    """What the person's typed interview has heard so far."""

    details: InterviewDetails | None = None
    """None before they have said anything, and while it cannot be read: the
    ending screen then falls back to the plain ending."""
    confirmed_profile: ConfirmedProfile | None = None
    """The profile's rows as the person last confirmed them for the
    interview's take; None until they confirmed any."""
    corrections_left: int = 0
    """How many more times the person may correct the interview's take from
    its profile; 0 once the limit or the time for it has passed."""


class VoiceCallStartRequest(BaseModel):
    """A voice call's start."""

    start_over: bool = False
    """The person asked to do their interview over: a closed interview is
    set aside for this call, instead of refusing it."""

    start_over_from: str | None = Field(default=None, max_length=64)
    """With ``start_over``, the interview the person saw end: their typed
    interview's session or the call that took it. It is set aside only while
    it is still their closed interview; otherwise the call starts as it
    would without ``start_over``."""

    language: str | None = Field(default=None, max_length=35)
    """The browser's language, as a BCP-47 tag such as ``es-MX``: the call
    starts in it when the call offers it, and in English otherwise."""


class InterviewStartRequest(BaseModel):
    """The typed interview's start."""

    screen_ending: str | None = Field(default=None, max_length=64)
    """The layout the person's screen shows while the interview runs:
    ``06-coverage-ring`` (the coverage meter) on a narrow one,
    ``02-profile-card`` (the profile panel) on a wide one. Both end on the
    profile card. Kept for the interview and stamped when it closes; any
    other value is ignored, as is a start without one."""

    start_over: bool = False
    """The person asked to do their interview over: a closed interview is
    set aside for a fresh typed one, instead of reopening it."""

    start_over_from: str | None = Field(default=None, max_length=64)
    """With ``start_over``, the interview the person saw end: their typed
    interview's session or the call that took it. It is set aside only while
    it is still their closed interview; otherwise the interview opens as it
    would without ``start_over``."""


def start_over_of(
    request: VoiceCallStartRequest | InterviewStartRequest | None,
) -> str | None:
    """The interview a start asks to set aside, or None for a plain start:
    ``start_over`` without the interview it names starts as without it."""
    if request is None or not request.start_over:
        return None
    return request.start_over_from


class InterviewFinishRequest(BaseModel):
    """The person's finish of their typed interview."""

    corrections: str | None = Field(default=None, max_length=MAX_CORRECTION_CHARS)
    """What they changed on the ending screen, handed off as their own words
    after the interview's."""

    profile: ConfirmedProfile | None = None
    """The profile's rows as they confirmed them, kept with the take once it
    stands on these corrections; absent, nothing is kept."""

    confirmed: bool = False
    """The person checked the profile and said it is right ("That's me"),
    with or without edits; every other way on sends nothing. Recorded on the
    take's row, never changing what the finish does."""


class VoiceCallFinishRequest(BaseModel):
    """The person's finish of a voice call."""

    corrections: str | None = Field(default=None, max_length=MAX_CORRECTION_CHARS)
    """What they changed on the ending screen, handed off as their own words
    after the call's."""

    profile: ConfirmedProfile | None = None
    """The profile's rows as they confirmed them, kept with the call's take
    once it stands on these corrections; absent, nothing is kept."""

    confirmed: bool = False
    """The person checked the profile and said it is right ("That's me"),
    with or without edits; every other way on sends nothing. Recorded on the
    take's row, never changing what the finish does."""
