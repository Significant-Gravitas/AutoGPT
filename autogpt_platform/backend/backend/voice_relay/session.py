"""One voice interview call: the browser's socket on one side, the vendor's
live session on the other.

The relay forwards audio both ways and owns every control of the call; the
browser only displays them:

- the wall clock and the turn cap, each with a nudge to sum up before it;
- the idle cutoff: nothing heard for ``idle_s``, Otto's own speech excluded;
- the scope guard, from a label per user turn and the interview's rule;
- the spend cap, from every priced usage row;
- the end tool: once Otto calls it after the person answered, the call ends
  after his goodbye (``end_tool``);
- re-attach: a dropped browser socket comes back on its resume ticket within
  ``reattach_s``, and what the call said on it meanwhile is replayed;
- vendor reconnect: a dropped vendor session is replaced by one seeded with
  the conversation so far, at most ``max_vendor_reconnects`` times;
- an end request from the person's other device, and the drain on deploys.

The person's microphone reaches the model and the recording through the echo
gate (``echo``): closed while Otto's first turn is probed for his own voice
coming back, then open, or, on a call whose microphone carries him, closed
while he is audible.

It also records the person's audio (``record``) and marks on the call's
record where each of Otto's turns ended in it, which is what the post-call
job cuts the recording into turns by. The call is pending a post-call job
from its start, and the call claims that job before it stops counting as
live (``postcall``).

The call's audio travels through its LiveKit room (``edge``); the control
socket carries the call's events, its captions and the resume ticket, and no
audio. The call opens everything at once: the model session, which is sent
nothing yet, the relay's join of the room, and the read of the person's first
name. It is ready once those have landed, the person's microphone is in the
room and their browser has taken Otto's track. Only then is it capped at what
the person's account has left of its voice budget and goes live, the browser
hears ``ready``, and the model is sent the call's opening, so the first token
paid for comes after the cap is set; with nothing left, it ends ``spend_cap``
before it goes live. An opening the model session does not take, by failing or by not
answering within ``VENDOR_SEND_TIMEOUT_S``, is that session dropped: it is
replaced the usual way, and its replacement opens the call instead. A call
that cannot get there ends before ``ready``, and the browser reads that as a
call that never started: its room could not be joined or was lost
(``room_error``), its model session did not open (``vendor_error``), the
person ended it from another device (``superseded``), their socket closed, or
no microphone came within ``Timing.ready_within_s`` (``client_gone``).

Browser to relay, after ``start``: JSON ``hangup`` and ``ping {id}``; a
binary frame is counted and dropped, and after ``MAX_UNREADABLE_TEXT`` text
frames the call cannot read the socket is closed (1008). Relay to browser: JSON ``ready``,
``user_text``, ``agent_text``, ``interrupted``, ``turn_complete``,
``wrap_up``, ``duplex {mode, by}``, ``details {details}`` (what the person
has said, for the profile that fills in as they talk), ``resumed``,
``ended`` and ``pong``. The
browser has no way to put text into the conversation: the server's notes are
the server's alone.
"""

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from backend.api.features.onboarding_dump.plan_context import answer_counts, call_turns
from backend.copilot.onboarding_interview import MAX_FIRST_TASK_CHARS
from backend.copilot.onboarding_interview_details import (
    InterviewDetails,
    rows_of,
    rows_text,
)
from backend.copilot.onboarding_interview_goals import END_SIGNAL_FIRST_TASK
from backend.copilot.onboarding_interview_scope import ScopeLabel, scope_verdict
from backend.copilot.onboarding_interview_voice import (
    DEFAULT_CALL_LANGUAGE,
    language_name,
    voice_interview_kickoff,
)
from backend.data.onboarding_interview_takes import (
    AnswerCounts,
    TakeEndReason,
    TakeMode,
    take_end_reason,
)
from backend.util.background import spawn_background_task
from backend.voice_relay import tokens, vad
from backend.voice_relay.config import (
    BURST_S,
    CAPS,
    IN_RATE,
    LIVE_CALL_REFRESH_S,
    MAX_CALL_TEXT_BYTES,
    MAX_FRAME_BYTES,
    MAX_UNREADABLE_TEXT,
    OUT_RATE,
    RELAY_ROOM_GRACE_S,
    RESUME_GRACE_S,
    SPEND_CAP_USD,
    TIMING,
    Caps,
    RoomCloseWhy,
    Timing,
)
from backend.voice_relay.details import DetailsReader
from backend.voice_relay.echo import (
    ECHO_NOTE,
    Duplex,
    EchoBy,
    LateCaptions,
    Overheard,
    Probe,
)
from backend.voice_relay.end_tool import (
    Answer,
    ToolCallLine,
    arg_names,
    judge,
    response_for,
    safe_name,
)
from backend.voice_relay.language import spoken_language
from backend.voice_relay.locks import (
    CONNECTING,
    ENDED,
    LIVE,
    RUNNING,
    CallStore,
    DuplexStats,
    EndToolStats,
    TurnMark,
)
from backend.voice_relay.metering import (
    CALL_SECONDS,
    CALLS,
    ECHO,
    END_TOOL_CALLS,
    FIRST_AUDIO_SECONDS,
    REPLY_SECONDS,
    ROOM_JOIN_SECONDS,
    UNPROMPTED_TURNS,
    VENDOR_CONNECT_SECONDS,
    VENDOR_FAILURES,
    CallMeter,
)
from backend.voice_relay.record import CallRecording
from backend.voice_relay.scope import ScopeClassifier
from backend.voice_relay.vendor import (
    AgentAudio,
    AgentText,
    FunctionCall,
    GoingAway,
    Interrupted,
    ToolCall,
    ToolResult,
    TurnComplete,
    Usage,
    UserText,
    VendorConnector,
    VendorEvent,
    VendorSession,
)
from backend.voice_relay.vendor_failure import Stage as VendorStage
from backend.voice_relay.vendor_failure import VendorFailure, vendor_failure
from backend.voice_relay.waits import bounded, stop

logger = logging.getLogger(__name__)

EndReason = Literal[
    # Otto called the end tool and its goodbye played.
    "finished",
    "wall_clock",
    "turn_cap",
    "idle",
    "scope",
    "spend_cap",
    "user_hangup",
    # Ended from the person's other device.
    "superseded",
    # The browser's socket dropped and did not come back.
    "client_gone",
    "vendor_error",
    # The relay could not join the call's room, or lost it.
    "room_error",
    # The pod's drain ran past its limit.
    "server_restart",
]

SERVER_NOTE = "[Server note, not said by the user] "
NUDGES = {
    "time": SERVER_NOTE
    + "About thirty seconds are left. In your next turn, sum up what you heard "
    "in one or two sentences and ask if you got it right. Ask nothing new.",
    "turns": SERVER_NOTE
    + "Only two turns are left. In your next turn, sum up what you heard in one "
    "or two sentences and ask if you got it right. Ask nothing new.",
}
GOODBYES: dict[EndReason, str] = {
    "scope": SERVER_NOTE
    + "End the call now: the user keeps asking for things outside this call. In "
    "one short, friendly sentence, say you'll stop here and they can finish "
    "setting up by typing. Ask nothing.",
}

# One send to the vendor: past it the send is given up, and a session that
# has died is replaced by the reconnect.
VENDOR_SEND_TIMEOUT_S = 2.0

# Close codes: a normal end, a socket that broke the protocol, and a server
# going away for a restart.
CLOSE_NORMAL = 1000
CLOSE_POLICY = 1008
CLOSE_SERVICE_RESTART = 1012
# The browser's old socket, replaced by a re-attach.
CLOSE_REPLACED = 4000

# How a failed Live connect or session reads in the log.
_VENDOR_STAGES: dict[VendorStage, str] = {
    "connect": "did not connect",
    "reconnect": "did not reconnect",
    "session": "session dropped",
}


class ClientSocket(Protocol):
    """The browser's socket, as the call uses it (Starlette's ``WebSocket``)."""

    async def receive(self) -> Mapping[str, Any]: ...

    async def send_text(self, data: str) -> None: ...

    async def close(self, code: int = 1000, reason: str | None = None) -> None: ...


class AudioLeg(Protocol):
    """The call's audio in its room (``edge.RoomLeg``).

    The person's audio reaches the call through ``Session.on_mic``; this is
    the rest of what the call does with its audio.
    """

    async def play(self, pcm: bytes) -> None:
        """Pass on Otto's speech, 24 kHz PCM16, as the vendor sends it."""
        ...

    def flush(self) -> None:
        """Drop what Otto has not said yet: the person talked over it."""
        ...

    async def otto_heard(self) -> None:
        """Return once the person's browser subscribes to Otto's speech."""
        ...

    async def close(self, *, play_out: bool) -> None:
        """Stop carrying the call's audio, once what Otto said has played
        when *play_out*."""
        ...


# What a room hands the call: the person's audio, whether their microphone
# is in the room, whether their audio has stalled while it stays there, and
# that the relay's own connection to the room is gone.
Hear = Callable[[bytes], Awaitable[None]]
Presence = Callable[[bool], None]
Stall = Callable[[bool], None]
Lost = Callable[[], None]


@runtime_checkable
class RoomEdge(Protocol):
    """Joins a call's LiveKit room for the relay (``edge.LiveKitEdge``)."""

    @property
    def rooms(self) -> int:
        """Rooms joined, or being joined, and not yet left."""
        ...

    async def join(
        self,
        *,
        call_id: str,
        user_id: str,
        ttl_s: float,
        hear: Hear,
        presence: Presence,
        stall: Stall,
        lost: Lost,
    ) -> AudioLeg: ...


@runtime_checkable
class RoomCloser(Protocol):
    """Closes a call's LiveKit room for good (``room_reaper.RoomReaper``)."""

    async def close(self, call_id: str, user_id: str, why: RoomCloseWhy) -> bool:
        """True once the room is closed; a close that fails is left to the
        sweep."""
        ...


# Ends after which nobody is left to hear Otto's last words, or the server
# must stop now: the call's room is left at once.
_LEAVE_AT_ONCE: frozenset[str] = frozenset(
    {"client_gone", "superseded", "server_restart", "room_error"}
)


@runtime_checkable
class EndTake(Protocol):
    """Records how a take ended on its row
    (``onboarding_interview_takes.end_take``)."""

    async def __call__(
        self,
        user_id: str,
        take_id: str,
        *,
        mode: TakeMode,
        started_at: datetime,
        ended_at: datetime,
        end_reason: TakeEndReason,
        counts: AnswerCounts,
        first_task_agreed: bool,
    ) -> None: ...


class _StartFailed(Exception):
    """The call could not open: its room, or its model session."""

    def __init__(self, reason: EndReason, error: str) -> None:
        super().__init__(error)
        self.reason: EndReason = reason
        self.error = error


class AgentTurn(BaseModel):
    index: int = 0
    text: str = ""
    audio_s: float = 0.0
    # When its first and its latest audio arrived (monotonic), or None while
    # silent.
    first_audio: float | None = None
    last_audio: float | None = None
    interrupted: bool = False
    # Whether anything of it has arrived: words, audio or a tool call.
    began: bool = False
    # Whether an end-tool call in it was refused: every later one in it is.
    end_refused: bool = False


class UserTurn(BaseModel):
    model_config = ConfigDict(frozen=True)

    # The agent turn this answers; -1 for words said before Otto's first.
    after: int
    text: str


class Session:
    def __init__(
        self,
        *,
        call_id: str,
        user_id: str,
        ws: ClientSocket,
        vendor: VendorConnector,
        store: CallStore,
        meter: CallMeter,
        classifier: ScopeClassifier | None,
        edge: RoomEdge,
        details_reader: DetailsReader | None = None,
        language: str = DEFAULT_CALL_LANGUAGE,
        first_name: str | None = None,
        read_first_name: Callable[[], Awaitable[str | None]] | None = None,
        detected_tools: list[str] | None = None,
        read_detected_tools: Callable[[], Awaitable[list[str]]] | None = None,
        caps: Caps = CAPS,
        timing: Timing = TIMING,
        started: float | None = None,
        on_end: Callable[[], None] | None = None,
        recording: CallRecording | None = None,
        reaper: RoomCloser | None = None,
        clock: Callable[[], float] = time.monotonic,
        record_take_end: EndTake | None = None,
    ) -> None:
        # Records the call on its take's row as it ends, once it went live.
        self.record_take_end = record_take_end
        # When the call went live, in seconds since the epoch.
        self.live_at: float | None = None
        # The call's monotonic clock: every moment the call keeps or compares
        # is read from it.
        self.clock = clock
        self.call_id = call_id
        self.user_id = user_id
        self.edge = edge
        # The REST API registered the call's room before it minted its token,
        # and the call closes it (``reaper``) once it is done with it.
        self.reaper = reaper
        self._room_closed = False
        # The call's audio in its room, once the relay has joined it.
        self.audio: AudioLeg | None = None
        self.ws = ws
        self.vendor = vendor
        self.store = store
        self.meter = meter
        self.classifier = classifier
        # Reads the person's details after each of their turns, for the
        # profile that fills in while they talk.
        self.details_reader = details_reader
        self._details_task: asyncio.Task | None = None
        self._details_again = False
        # The latest read that filled any row, which the next one starts from.
        self.details: InterviewDetails | None = None
        # The language the call started in, and how many of Otto's turns came
        # out plainly in another one, counted for the call's log.
        self.language = language
        self.off_language_turns = 0
        # The person's first name, or how to read it: the read runs beside
        # the call's opening.
        self.first_name = first_name
        self.read_first_name = read_first_name
        # Tools detected from the person's connected inbox, read beside the
        # call's opening.
        self.detected_tools: list[str] = list(detected_tools or ())
        self.read_detected_tools = read_detected_tools
        self.caps = caps
        self.timing = timing
        # The person's audio, and where each of Otto's turns ended in it.
        self.recording = recording
        self.turn_marks: list[TurnMark] = []
        # Whether this process holds the call's post-call job.
        self.postcall_claimed = False
        # When the start message arrived (monotonic): the first audio is
        # measured from here.
        self.started = self.clock() if started is None else started
        # Called once the call's shared state is released, before the relay
        # waits on the browser's socket again.
        self.on_end = on_end
        self.ended = asyncio.Event()
        self.closed = asyncio.Event()
        self.end_reason: EndReason | None = None
        self.error: str | None = None
        self.tasks: set[asyncio.Task] = set()
        self.t0: float | None = None
        self.first_audio_s: float | None = None
        # The browser side.
        self._send_lock = asyncio.Lock()
        # Held through a re-attach, and by the call's end while it tells the
        # browser, so the end reaches the socket a re-attach brings.
        self._attach_lock = asyncio.Lock()
        self._socket_done = asyncio.Event()
        self.upstream_task: asyncio.Task | None = None
        self.client_gone = False
        self.detached_at: float | None = None
        self.outbox: list[str] = []
        self.outbox_bytes = 0
        # A message did not fit the outbox: nothing after it is kept either,
        # so a replay never skips one.
        self.outbox_full = False
        self.reattaches = 0
        # The vendor side.
        self.live: VendorSession | None = None
        self.reconnecting = False
        self.vendor_reconnects = 0
        # Whether the running session sent its closing notice (GoAway): a
        # drop after it is the reset the vendor warned of.
        self.vendor_notice = False
        # Audio, in samples.
        self.received = self.forwarded = self.dropped = self.agent_out = 0
        self.bad_frames = 0
        self.bucket = BURST_S * IN_RATE
        self.bucket_at = self.clock()
        # The idle cutoff counts quiet time while Otto's audio is not playing,
        # which it is estimated to do until playout_end.
        self.playout_end = 0.0
        self.quiet_s = 0.0
        # When the voice detector last heard the person (monotonic), until
        # Otto's next turn answers it: the reply's latency runs from there.
        self.last_heard: float | None = None
        # Since when the person's microphone has been out of the room, or
        # None while it is in, and whether its audio has stalled while it
        # stays there (muted, or a connection reconnecting). The room's audio
        # reaches the call once the call is live.
        self.away_since: float | None = None
        self.stalled = False
        self.hearing_room = False
        # Set whenever the person's microphone comes into the room or leaves
        # it: what a call waiting to be ready wakes on.
        self._presence_changed = asyncio.Event()
        # The conversation.
        self.turns: list[AgentTurn] = []
        self.cur = AgentTurn()
        self.generating = False
        self.user_buf = ""
        self.user_turns: list[UserTurn] = []
        # The controls.
        self.labels: list[ScopeLabel] = []
        self.scope_queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self.wrapping: EndReason | None = None
        self.wrap_started = 0.0
        self.wrap_deadline = 0.0
        self.finish_called = False
        self.finish_at = 0.0
        self.first_task: str | None = None
        self.nudged: set[str] = set()
        # What the person has said since Otto's last turn played out, which
        # the end tool needs (``end_tool``), and whether the relay prompted
        # Otto since his last turn: the call's opening, a note, a tool's
        # answer or a reconnect.
        self.answer = Answer()
        self.prompted = True
        self.end_tool = EndToolStats()
        self.tool_calls: dict[str, int] = {}
        # End-tool rounds refused in a turn that already had one refused:
        # each counts as one of Otto's turns toward the turn cap.
        self.refused_rounds = 0
        # Whether the microphone carries Otto (``echo``): probed during his
        # first turn, from probe_from until probe_ends (monotonic), then full
        # or half, and what made it half.
        self.duplex: Duplex = "probing"
        self.echo_by: EchoBy | None = None
        self.probe = Probe()
        self.probe_from: float | None = None
        self.probe_ends: float | None = None
        self.probe_share: float | None = None
        # On a full-duplex call, speech heard while Otto is audible, kept until
        # his next turn begins, and the spans of the recording, in samples,
        # judged his voice.
        self.overheard: Overheard | None = None
        self.echo_spans: list[tuple[int, int]] = []
        # A stretch judged the person's whose caption may still arrive, until
        # Otto's next turn ends.
        self.late: LateCaptions | None = None

    # --- lifecycle --------------------------------------------------------

    def elapsed(self) -> float:
        return self.clock() - self.t0 if self.t0 is not None else 0.0

    def end(self, reason: EndReason) -> None:
        if self.end_reason is None:
            self.end_reason = reason
            logger.info(
                f"Voice call {self.call_id} ending: {reason} after "
                f"{len(self.turns)} turns"
            )
        self.ended.set()

    def spawn(self, coro: Coroutine[Any, Any, object], name: str) -> asyncio.Task:
        task = asyncio.create_task(self._guard(coro, name), name=name)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        # A task cancelled before its first step never ran *coro*: closing it
        # then lets it go without a "never awaited" warning.
        task.add_done_callback(lambda _: coro.close())
        return task

    async def _guard(self, coro: Coroutine[Any, Any, object], name: str) -> None:
        try:
            await coro
        except Exception as error:
            if not self.ended.is_set():
                logger.exception(f"Voice call {self.call_id}: {name} failed")
                self.error = f"{name}: {type(error).__name__}"
                self.end("vendor_error")

    async def run(self) -> None:
        """Run the call to its end, then report how it ended."""
        await self.store.pend_postcall()
        # Held from here, so no other process's sweep takes the job of a call
        # still running; the call's refresh holds it on.
        self.postcall_claimed = await self.store.claim_postcall()
        try:
            # Read from the start: a socket that closes before the call is
            # ready ends it (``detach``).
            self.upstream_task = self.spawn(self.upstream(self.ws), "upstream")
            live = await self._open()
            self.live = live
            await self._until_ready()
            if self.ended.is_set():
                # It ended before it was ready: it never went live.
                return
            await self._go_live(live)
            await self.ended.wait()
        except asyncio.CancelledError:
            # The server is shutting down under the call.
            self.end("server_restart")
            raise
        except _StartFailed as failed:
            self.error = failed.error
            self.end(failed.reason)
        finally:
            await stop(self.tasks)
            await self.close_vendor()
            await self.finish()

    async def _open(self) -> VendorSession:
        """The call's model session, with its room joined and the person's
        first name read, the three side by side. The session is sent nothing
        yet.

        Raises ``_StartFailed`` naming the side that failed. A model session
        opened for a room the relay could not join is closed.
        """
        # Each held to the call's end, which gathers it, so a join that failed
        # while the vendor connect failed too still has its error read.
        joining = asyncio.create_task(self.join_room(), name="room_join")
        self.tasks.add(joining)
        naming = asyncio.create_task(self._read_first_name(), name="first_name")
        self.tasks.add(naming)
        detecting = asyncio.create_task(
            self._read_detected_tools(), name="detected_tools"
        )
        self.tasks.add(detecting)
        connecting = self.clock()
        try:
            live = await bounded(
                self.vendor.connect(), timeout=self.timing.vendor_connect_timeout_s
            )
        except Exception as error:
            failure = self._vendor_failed("connect", error)
            raise _StartFailed(
                "vendor_error", f"connect: {failure.summary()}"
            ) from error
        vendor_s = self.clock() - connecting
        VENDOR_CONNECT_SECONDS.observe(vendor_s)
        try:
            room_s = await joining
            await naming
            await detecting
        except Exception as error:
            await live.close()
            logger.warning(
                f"Voice call {self.call_id}: the relay could not join its room "
                f"({type(error).__name__})"
            )
            raise _StartFailed("room_error", f"room: {type(error).__name__}") from error
        except asyncio.CancelledError:
            await live.close()
            raise
        logger.info(
            f"Voice call {self.call_id}: the model connected in {vendor_s:.2f}s and "
            f"the relay joined the room in {room_s:.2f}s"
        )
        return live

    async def _read_first_name(self) -> None:
        if self.read_first_name is not None:
            self.first_name = await self.read_first_name()

    async def _read_detected_tools(self) -> None:
        if self.read_detected_tools is None:
            return
        try:
            self.detected_tools = list(await self.read_detected_tools())
        except Exception:
            logger.info(
                f"Voice call {self.call_id}: detected inbox tools could not be read"
            )

    async def _until_ready(self) -> None:
        """Wait until the call can be heard both ways: the person's microphone
        is in the room, and their browser has taken Otto's track, so his first
        word reaches someone. Or until it ends first: the room lost
        (``on_room_lost``), the socket closed (``detach``), the person ending
        it from another device, or nothing heard of them within
        ``Timing.ready_within_s`` of the start."""
        audio = self.audio
        if audio is None:
            return
        heard = asyncio.create_task(audio.otto_heard(), name="otto_heard")
        self.tasks.add(heard)
        ended = asyncio.create_task(self.ended.wait(), name="ended")
        self.tasks.add(ended)
        deadline = self.started + self.timing.ready_within_s
        while not self.ended.is_set():
            if heard.done() and self.away_since is None:
                return
            now = self.clock()
            if now >= deadline:
                logger.info(
                    f"Voice call {self.call_id}: not ready "
                    f"{self.timing.ready_within_s:.0f}s after its start "
                    f"(microphone {'in' if self.away_since is None else 'not in'} "
                    f"the room, Otto's track {'' if heard.done() else 'not '}taken)"
                )
                self.end("client_gone")
                return
            if await self.store.end_requested():
                self.end("superseded")
                return
            self._presence_changed.clear()
            presence = asyncio.create_task(self._presence_changed.wait())
            # Otto's track, once taken, has nothing more to wake this for.
            waits = {ended, presence} if heard.done() else {heard, ended, presence}
            try:
                await asyncio.wait(
                    waits,
                    timeout=min(self.timing.end_flag_poll_s, deadline - now),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                presence.cancel()

    async def _go_live(self, live: VendorSession) -> None:
        """The call is ready: it is capped at what the person's account has
        left of its voice budget and goes live, the browser hears ``ready``,
        and then the model is sent the call's opening, so the first token paid
        for comes after the cap is set. With nothing left (what an earlier
        call spent landed after the start was admitted), it ends ``spend_cap``
        before it goes live, and the model is sent nothing. A budget that
        does not apply, or could not be read, leaves the per-call cap."""
        ready_at = self.clock()
        left = await self.store.voice_budget_left()
        if self.ended.is_set():
            # It ended while the budget was read: it never went live.
            return
        if left is not None:
            if left <= 0:
                self.end("spend_cap")
                return
            self.meter.cap_usd = min(SPEND_CAP_USD, left)
        self.t0 = ready_at
        self.live_at = time.time()
        self.bucket_at = self.t0
        await self.store.advance(
            LIVE,
            moves_from=(None, CONNECTING),
            connect_s=round(self.t0 - self.started, 3),
        )
        ticket = tokens.mint_resume(
            self.user_id, self.call_id, self.caps.max_call_s + RESUME_GRACE_S
        )
        await self.send_json(
            {
                "type": "ready",
                "call_id": self.call_id,
                "caps": self.caps.as_message(),
                "resume": ticket,
            }
        )
        self.hearing_room = True
        self.spawn(self.downstream(live), "downstream")
        self.spawn(self.watchdog(), "watchdog")
        if self.classifier is not None:
            self.spawn(self.scope_worker(self.classifier), "scope")
        # Off the call's own wait, so a send that stalls holds up nothing.
        self.spawn(self._send_opening(live), "opening")

    async def _send_opening(self, live: VendorSession) -> None:
        """Send *live* the call's opening. Every call starts with the
        microphone closed until Otto's first turn has played, so a session that
        stays up without it would never hear the person: one that does not
        take it is dropped, and its replacement opens the call."""
        if live is not self.live or self.reconnecting:
            return
        opening = voice_interview_kickoff(
            self.first_name, self.language, detected_tools=self.detected_tools
        )
        try:
            await bounded(
                live.send_note(opening, turn_complete=True),
                timeout=VENDOR_SEND_TIMEOUT_S,
            )
        except Exception as error:
            logger.info(
                f"Voice call {self.call_id}: opening not sent ({type(error).__name__})"
            )
            self._vendor_dropped(live, error)

    async def finish(self) -> None:
        reason: EndReason = self.end_reason or "vendor_error"
        elapsed = self.elapsed()
        # A stretch still open when the call ends is the person's.
        self._release_overheard()
        try:
            await self.meter.unreported(
                sent_samples=self.forwarded,
                received_samples=self.agent_out,
                cut_off_reply=self.generating,
                why="listening after the last usage report",
            )
            await self.meter.flush()
            # Before the call stops counting as live, so no other process's
            # sweep takes the job from under this one, when the claim at the
            # start did not go through.
            self.postcall_claimed = await self.store.claim_postcall()
            # A post-call job that took the call meanwhile keeps the status it
            # wrote, and the end reason it ran on.
            await self.store.advance(
                ENDED,
                moves_from=(None, *RUNNING),
                guarded={"end_reason": reason},
                ended_at=round(time.time(), 3),
                elapsed_s=round(elapsed, 1),
                end_tool=self.end_tool.model_dump(),
                duplex=self._duplex_stats(),
                agent_turns=len(self.turns),
                usd=round(self.meter.usd, 6),
                first_task=self.first_task,
                error=self.error,
                reattaches=self.reattaches,
                vendor_reconnects=self.vendor_reconnects,
                transcript=self.transcript(),
                live_details=(
                    self.details.model_dump(mode="json") if self.details else None
                ),
            )
            self._record_take_end(reason)
            if self.off_language_turns:
                logger.info(
                    f"Voice call {self.call_id}: {self.off_language_turns} of "
                    f"{len(self.turns)} turns of Otto's not in the call's "
                    f"language ({self.language})"
                )
            if self.duplex == "probing":
                logger.info(
                    f"Voice call {self.call_id}: the call ended before the echo "
                    f"probe decided, after {self.probe.frames} microphone frames"
                )
            # Before the browser hears the call ended, so it can start another.
            await self.store.release()
        finally:
            if self.on_end is not None:
                self.on_end()
        CALLS.labels(reason=reason).inc()
        CALL_SECONDS.observe(elapsed)
        try:
            async with self._attach_lock:
                if self.detached_at is not None:
                    self.client_gone = True
                await self.send_json(
                    {"type": "ended", "reason": reason, "elapsed_s": round(elapsed, 1)}
                )
                if not self.client_gone:
                    code = (
                        CLOSE_SERVICE_RESTART
                        if reason == "server_restart"
                        else CLOSE_NORMAL
                    )
                    await self._close(self.ws, code)
        finally:
            try:
                await self.leave_room(reason)
            finally:
                self.closed.set()
                self._socket_done.set()

    def _record_take_end(self, reason: EndReason) -> None:
        """Record the call on its take's row, in the background so its end
        waits on nothing: when it went live and ended, why, its first task,
        and the person's answers counted from the captions, which its
        transcript of record later replaces (``postcall``). A call that
        never went live has no row."""
        if self.record_take_end is None or self.live_at is None:
            return
        spawn_background_task(
            self.record_take_end(
                self.user_id,
                self.call_id,
                mode="voice",
                started_at=datetime.fromtimestamp(self.live_at, UTC),
                ended_at=datetime.now(UTC),
                end_reason=take_end_reason("voice", reason),
                counts=answer_counts(call_turns(self.transcript())),
                first_task_agreed=bool(self.first_task),
            ),
            name=f"voice-take-end-{self.call_id[:12]}",
        )

    def _duplex_stats(self) -> dict[str, object]:
        """The call's echo gate as its record keeps it (``DuplexStats``)."""
        return DuplexStats(
            mode=self.duplex,
            by=self.echo_by,
            probe_share=self.probe_share,
            echo_spans=self.echo_spans,
        ).model_dump()

    async def leave_room(self, reason: EndReason) -> None:
        """Stop carrying the call's audio: Otto's last words play out in the
        room first, unless nobody is left to hear them or the server must
        stop. Then the call's room is closed, joined or not."""
        audio = self.audio
        try:
            if audio is not None:
                await audio.close(play_out=reason not in _LEAVE_AT_ONCE)
        except Exception:
            logger.warning(
                f"Voice call {self.call_id}: its audio did not close cleanly",
                exc_info=True,
            )
        await self._close_room("call_end")

    async def _close_room(self, why: RoomCloseWhy) -> None:
        reaper = self.reaper
        if reaper is None or self._room_closed:
            return
        try:
            self._room_closed = await reaper.close(self.call_id, self.user_id, why)
        except Exception:
            logger.warning(
                f"Voice call {self.call_id}: its room was not closed", exc_info=True
            )

    async def close_vendor(self) -> None:
        live, self.live = self.live, None
        if live is not None:
            await live.close()

    # --- the call's room --------------------------------------------------

    async def join_room(self) -> float:
        """Take the call's audio into its LiveKit room, and return how long the
        join took. Raises whatever the join failed with."""
        # Away until the person's microphone is found in the room.
        self.away_since = self.clock()
        joining = self.clock()
        self.audio = await self.edge.join(
            call_id=self.call_id,
            user_id=self.user_id,
            ttl_s=self.caps.max_call_s + RELAY_ROOM_GRACE_S,
            hear=self.hear_room,
            presence=self.on_presence,
            stall=self.on_stall,
            lost=self.on_room_lost,
        )
        room_s = self.clock() - joining
        ROOM_JOIN_SECONDS.observe(room_s)
        return room_s

    def on_room_lost(self) -> None:
        """The relay's own connection to the call's room is gone past the
        SDK's reconnect: nothing the person says reaches the call any more,
        so it ends at once."""
        if not self.ended.is_set():
            self.error = "room: lost"
            self.end("room_error")

    async def hear_room(self, pcm: bytes) -> None:
        """The person's audio from the room, taken once the call is live."""
        if self.hearing_room and not self.ended.is_set():
            await self.on_mic(pcm)

    def on_presence(self, present: bool) -> None:
        """The person's microphone came into the room, or left it, as
        LiveKit's own reconnect can make it do."""
        self._presence_changed.set()
        if present:
            self.away_since = None
            return
        if self.away_since is None:
            self.away_since = self.clock()
        if not self.ended.is_set():
            # Their audio stopped, maybe mid-sentence: close their open turn
            # so it does not hang the vendor's turn detection.
            self.spawn(
                self._vendor_call("stream end", lambda live: live.end_audio_stream()),
                "stream_end",
            )

    def on_stall(self, stalled: bool) -> None:
        """The person's audio stopped, or came back, while they stayed in the
        room: nothing they say can be heard meanwhile, so the idle clock
        waits."""
        self.stalled = stalled

    # --- the browser's socket ---------------------------------------------

    async def send_json(self, message: Mapping[str, object]) -> None:
        if self.client_gone:
            return
        async with self._send_lock:
            await self._send_locked(json.dumps(message))

    async def _send_locked(self, text: str) -> None:
        """Send on the call's socket, or keep it for a re-attach while the
        browser is away. The send lock is held."""
        if self.client_gone:
            return
        if self.detached_at is not None:
            fits = self.outbox_bytes + len(text) <= self.timing.outbox_bytes
            if self.outbox_full or not fits:
                self.outbox_full = True
                return
            self.outbox.append(text)
            self.outbox_bytes += len(text)
            return
        ws = self.ws
        try:
            await bounded(ws.send_text(text), timeout=self.timing.socket_timeout_s)
        except Exception:
            # Failed or stalled: the browser is no longer reading.
            self.detach("send failed", ws)

    async def _close(self, ws: ClientSocket, code: int) -> None:
        try:
            await bounded(ws.close(code=code), timeout=self.timing.socket_timeout_s)
        except Exception:
            logger.debug(f"Voice call {self.call_id}: socket did not close cleanly")

    def detach(self, why: str, ws: ClientSocket | None = None) -> None:
        """The browser's socket is gone: hold the call for a re-attach. Before
        the call is ready the browser has no ticket to come back with, so the
        call ends."""
        if ws is not None and ws is not self.ws:
            return
        if self.detached_at is not None or self.ended.is_set():
            return
        if self.t0 is None:
            logger.info(f"Voice call {self.call_id}: browser gone before ready ({why})")
            self.end("client_gone")
            return
        self.detached_at = self.clock()
        self._socket_done.set()
        # The person's audio goes on through the room meanwhile.
        logger.info(f"Voice call {self.call_id}: browser detached ({why})")

    async def attach(self, ws: ClientSocket) -> asyncio.Event:
        """Make *ws* the call's socket (a re-attach after a drop or a reload).

        Returns an event set once the call is done with *ws*.
        """
        async with self._attach_lock:
            old = self.ws
            # From here on the old socket hears nothing: what the call says is
            # kept for *ws*.
            if self.detached_at is None:
                self.detached_at = self.clock()
            away_since = self.detached_at
            if self.upstream_task is not None and not self.upstream_task.done():
                self.upstream_task.cancel()
            if old is not ws:
                await self._close(old, CLOSE_REPLACED)
            # Switched once the old socket is closed, under the send lock, so
            # nothing the call says lands ahead of ``resumed`` and what was
            # kept.
            async with self._send_lock:
                self._socket_done.set()
                self._socket_done = asyncio.Event()
                self.ws = ws
                gap = self.clock() - away_since
                outbox, self.outbox, self.outbox_bytes = self.outbox, [], 0
                self.outbox_full = False
                self.detached_at = None
                self.reattaches += 1
                logger.info(
                    f"Voice call {self.call_id}: browser re-attached after "
                    f"{gap:.1f}s, {len(outbox)} messages replayed"
                )
                resumed = {"type": "resumed", "gap_s": round(gap, 3)}
                await self._send_locked(json.dumps(resumed))
                for text in outbox:
                    await self._send_locked(text)
            self.upstream_task = self.spawn(self.upstream(ws), "upstream")
            return self._socket_done

    async def upstream(self, ws: ClientSocket) -> None:
        unreadable = 0
        while not self.ended.is_set():
            message: Mapping[str, Any]
            try:
                message = await ws.receive()
            except Exception:
                message = {"type": "websocket.disconnect"}
            if message.get("type") == "websocket.disconnect":
                self.detach(f"disconnect {message.get('code')}", ws)
                return
            if message.get("bytes") is not None:
                # The person's audio takes the room, never the socket.
                self.bad_frames += 1
                continue
            text = message.get("text")
            if not text or await self.on_control(text):
                continue
            unreadable += 1
            if unreadable >= MAX_UNREADABLE_TEXT:
                await self._close(ws, CLOSE_POLICY)
                self.detach(f"{unreadable} unreadable control messages", ws)
                return

    async def on_mic(self, pcm: bytes) -> None:
        now = self.clock()
        if not pcm or len(pcm) > MAX_FRAME_BYTES or len(pcm) % 2:
            self.bad_frames += 1
            return
        samples = len(pcm) // 2
        # No client can push audio into the vendor's context faster than real
        # time: past the burst, frames are dropped, not buffered.
        self.bucket = min(
            self.bucket + (now - self.bucket_at) * IN_RATE, BURST_S * IN_RATE
        )
        self.bucket_at = now
        if samples > self.bucket:
            self.dropped += samples
            return
        self.bucket -= samples
        self.received += samples
        # From here the call takes the audio as the echo gate lets it through:
        # the model, the recording and every count of the person's speech.
        pcm = await self._gated(pcm, now)
        if self.recording is not None:
            self.recording.append(pcm)
        if vad.heard(pcm):
            self.quiet_s = 0.0
            self.last_heard = now
            self.answer.hear(samples / IN_RATE, now)
            self._overhear(samples, now)
        live = self.live
        if self.wrapping or self.reconnecting or live is None:
            return
        try:
            await bounded(live.send_audio(pcm), timeout=VENDOR_SEND_TIMEOUT_S)
        except Exception:
            # The vendor socket is going down; downstream reconnects it.
            return
        self.forwarded += samples

    async def _gated(self, pcm: bytes, now: float) -> bytes:
        """*pcm* as the call takes it (``echo``): silence of the same length
        while Otto's first turn is probed, and on a half-duplex call while he
        is audible."""
        if self.duplex == "probing":
            await self._probe(pcm, now)
        return pcm if self.mic_open(now) else bytes(len(pcm))

    def mic_open(self, now: float) -> bool:
        """Whether the person's microphone reaches the call now, past the
        echo gate: never while the probe runs, always on a full-duplex call,
        and on a half-duplex one once Otto is no longer audible."""
        if self.duplex == "probing":
            return False
        return (
            self.duplex == "full" or now >= self.playout_end + self.timing.echo_tail_s
        )

    async def _probe(self, pcm: bytes, now: float) -> None:
        """Count the microphone while Otto's first turn plays; decide the
        call's duplex once it has played out."""
        if self.probe_ends is not None and now >= self.probe_ends:
            await self._decide_duplex()
        elif self.probe_from is not None and now >= self.probe_from:
            self.probe.count(heard=vad.heard(pcm), seconds=len(pcm) / 2 / IN_RATE)

    async def _decide_duplex(self) -> None:
        """The probe's verdict: the share of microphone frames heard as
        speech while Otto's first turn played, logged on every call. Too
        little microphone to judge by is no evidence of echo, and no share."""
        probe = self.probe
        if not probe.judged:
            self.probe_share = None
            self.duplex = "full"
            logger.info(
                f"Voice call {self.call_id}: the echo probe counted only "
                f"{probe.seconds:.1f}s of the microphone while Otto's first turn "
                f"played, too little to judge: full-duplex"
            )
            return
        self.probe_share = round(probe.share, 3)
        mode: Duplex = "half" if probe.carries_otto else "full"
        logger.info(
            f"Voice call {self.call_id}: the echo probe heard speech in "
            f"{probe.share:.0%} of {probe.frames} microphone frames while Otto's "
            f"first turn played: {mode}-duplex"
        )
        if mode == "half":
            await self._go_half("probe")
        else:
            self.duplex = "full"

    async def _go_half(self, by: EchoBy) -> None:
        """From now on the microphone is silence while Otto is audible."""
        self.duplex = "half"
        self.echo_by = by
        ECHO.labels(by=by).inc()
        await self.send_json({"type": "duplex", "mode": "half", "by": by})

    def _overhear(self, samples: int, now: float) -> None:
        """On a full-duplex call, keep speech the voice detector heard while
        Otto was audible as an overheard stretch, with what is heard after it,
        until his next turn begins (``echo``)."""
        if self.duplex != "full":
            return
        audible = now < self.playout_end + self.timing.echo_tail_s
        stretch = self.overheard
        if stretch is None:
            if not audible:
                return
            # Where this frame starts in the recording.
            stretch = self.overheard = Overheard(
                start=self.received - samples, end=self.received
            )
        stretch.hear(samples / IN_RATE, otto_audible=audible, end=self.received)

    async def on_user_text(self, text: str, now: float) -> None:
        """A caption of the person's: kept in an overheard stretch while one
        is open, until it is judged, and judged with a stretch whose caption
        came late (``LateCaptions``). Either way the browser shows it at once,
        and, unless it is caught as Otto's or may be his, it counts toward an
        answer."""
        if self.overheard is not None:
            self.overheard.text += text
            counts = True
        else:
            self.user_buf += text
            counts = await self._late_caption(text)
        if counts:
            self.answer.caption(text, now)
        await self.send_json({"type": "user_text", "text": text})

    async def _judge_overheard(self) -> None:
        """Judge the overheard stretch as Otto's next turn begins: by then the
        vendor has usually closed the person's turn and its caption is whole.
        One mostly heard over him is judged again on each caption that comes
        late, until his turn ends."""
        stretch = self.overheard
        if stretch is None:
            return
        self.overheard = None
        otto_turns = tuple(turn.text for turn in self.turns[-2:])
        if stretch.is_otto(*otto_turns):
            await self._caught_echo(stretch)
            return
        if stretch.may_be_otto(*otto_turns):
            self._answers_nothing(stretch)
        if stretch.mostly_over:
            self.late = LateCaptions(
                stretch=stretch,
                otto_turns=otto_turns,
                kept_from=len(self.user_buf),
            )
        self.user_buf += stretch.text

    async def _late_caption(self, text: str) -> bool:
        """Judge a stretch whose caption came late again with *text*; whether
        *text* counts toward an answer: not once the stretch is caught as
        Otto's, its words dropped from the person's, nor while it may be his."""
        late = self.late
        if late is None:
            return True
        if late.caption(text):
            self.late = None
            self.user_buf = self.user_buf[: late.kept_from]
            await self._caught_echo(late.stretch)
            return False
        if late.stretch.may_be_otto(*late.otto_turns):
            self._answers_nothing(late.stretch)
            return False
        return True

    def _answers_nothing(self, stretch: Overheard) -> None:
        """One word of Otto's, heard mostly over him, may be his echo though
        too short to be judged his: what the person had said counts as no
        answer to him. The call stays as it is, and the word the person's."""
        logger.info(
            f"Voice call {self.call_id}: one word of Otto's heard mostly over him "
            f"({_heard_over_and_clear(stretch)}): no answer"
        )
        self.answer.forget()

    def _release_overheard(self) -> None:
        """A stretch the call will not judge is the person's."""
        self.late = None
        stretch = self.overheard
        if stretch is not None:
            self.overheard = None
            self.user_buf += stretch.text

    async def _caught_echo(self, stretch: Overheard) -> None:
        """Otto's words came back as the person's, in *stretch*: the call is
        half-duplex for good, its span of the recording goes on the call's
        record, the caption is dropped with what it made count as an answer,
        and the model is told, once, unless the call is already saying
        goodbye."""
        logger.info(
            f"Voice call {self.call_id}: speech heard over Otto was his own words "
            f"({_heard_over_and_clear(stretch)}): half-duplex from here"
        )
        self.echo_spans.append(stretch.span)
        self.answer.forget()
        await self._go_half("captions")
        # On the call's record at once, so a call whose pod dies is
        # transcribed with it silenced too.
        await self.store.record(duplex=self._duplex_stats())
        if self.wrapping or self.finish_called:
            return
        self.prompted = True
        await self._vendor_call(
            "echo note",
            lambda live: live.send_note(SERVER_NOTE + ECHO_NOTE, turn_complete=True),
        )

    async def on_control(self, text: str) -> bool:
        """Act on one of the browser's control messages; whether it could
        be read: a JSON object of at most ``MAX_CALL_TEXT_BYTES``. One of a
        type the call does not know is read, and ignored."""
        if len(text.encode()) > MAX_CALL_TEXT_BYTES:
            return False
        try:
            message = json.loads(text)
        except ValueError:
            return False
        if not isinstance(message, dict):
            return False
        kind = message.get("type")
        if kind == "hangup":
            self.end("user_hangup")
        elif kind == "ping":
            ping_id = message.get("id")
            echoable = isinstance(ping_id, int) and not isinstance(ping_id, bool)
            echoable = echoable or (isinstance(ping_id, str) and len(ping_id) <= 64)
            await self.send_json({"type": "pong", "id": ping_id if echoable else None})
        return True

    # --- the vendor's session ---------------------------------------------

    async def _vendor_call(
        self, what: str, call: Callable[[VendorSession], Awaitable[None]]
    ) -> bool:
        """Send something to the vendor, tolerating a session going down."""
        live = self.live
        if live is None or self.reconnecting:
            return False
        try:
            await bounded(call(live), timeout=VENDOR_SEND_TIMEOUT_S)
            return True
        except Exception as error:
            logger.info(
                f"Voice call {self.call_id}: {what} not sent ({type(error).__name__})"
            )
            return False

    def _vendor_failed(self, stage: VendorStage, error: BaseException) -> VendorFailure:
        """Log and count a failed Live connect or session with what the
        vendor said about why: its HTTP status, or its close code and reason,
        with no key, token or URL credential, and nothing from a close
        reason's first quote mark on (``VendorFailure.describe``)."""
        failure = vendor_failure(
            error, after_notice=stage == "session" and self.vendor_notice
        )
        VENDOR_FAILURES.labels(stage=stage, reason=failure.reason).inc()
        logger.warning(
            f"Voice call {self.call_id}: Gemini Live {_VENDOR_STAGES[stage]}: "
            f"{failure.describe()}"
        )
        return failure

    async def downstream(self, live: VendorSession) -> None:
        try:
            async for event in live.events():
                await self.on_event(event)
            raise ConnectionError("the vendor's stream ended")
        except Exception as error:
            self._vendor_dropped(live, error)

    def _vendor_dropped(self, live: VendorSession, error: Exception) -> None:
        """*live* failed with *error*: replace it, unless it is already
        replaced, the call is over, or a replacement is under way. The call is
        marked as reconnecting before the replacement is spawned, so a session
        whose stream ends while a send to it fails is replaced once."""
        if live is not self.live or self.ended.is_set() or self.reconnecting:
            return
        self.reconnecting = True
        self.spawn(self.reconnect_vendor(error), "vendor_reconnect")

    async def reconnect_vendor(self, error: Exception) -> None:
        """Replace a dropped vendor session with one that knows the call so far.

        Only the relay can: it holds the conversation, the timers and the
        browser's socket, so the person hears a short apology, not a dead line.
        """
        dropped_at = self.clock()
        self.reconnecting = True
        # The replacement starts on the call so far, the person's words in it.
        self._release_overheard()
        failure = self._vendor_failed("session", error)
        await self.meter.unreported(
            sent_samples=self.forwarded,
            received_samples=self.agent_out,
            cut_off_reply=self.generating,
            why="vendor session dropped",
        )
        if self.cur.first_audio is not None or self.cur.text:
            self.cur.interrupted = True
            self.playout_end = dropped_at
            self._flush()
            await self.send_json({"type": "interrupted"})
            await self.on_turn_complete()
        await self.close_vendor()
        if self.ended.is_set():
            return
        if self.vendor_reconnects >= self.timing.max_vendor_reconnects:
            self.error = f"vendor: {failure.summary()}"
            self.end("vendor_error")
            return
        self.vendor_reconnects += 1
        try:
            live = await bounded(
                self.vendor.connect(), timeout=self.timing.vendor_connect_timeout_s
            )
        except Exception as reconnect_error:
            refused = self._vendor_failed("reconnect", reconnect_error)
            self.error = f"vendor reconnect: {refused.summary()}"
            self.end("vendor_error")
            return
        try:
            # The replacement opens on the call so far, which prompts its turn.
            await bounded(
                live.send_note(self.reseed_text(), turn_complete=True),
                timeout=VENDOR_SEND_TIMEOUT_S,
            )
        except Exception as reseed_error:
            await live.close()
            refused = self._vendor_failed("reconnect", reseed_error)
            self.error = f"vendor reconnect: {refused.summary()}"
            self.end("vendor_error")
            return
        except BaseException:
            # The call ended while the replacement was being opened: it is
            # closed here, since nothing else holds it yet.
            await live.close()
            raise
        if self.ended.is_set():
            await live.close()
            return
        self.live = live
        self.vendor_notice = False
        self.reconnecting = False
        self.prompted = True
        self.spawn(self.downstream(live), "downstream")
        logger.info(
            f"Voice call {self.call_id}: vendor reconnected in "
            f"{self.clock() - dropped_at:.2f}s"
        )

    def reseed_text(self) -> str:
        """The opening of a replacement session: the call so far, as text."""
        lines = [
            f"{'Otto' if line['who'] == 'otto' else 'User'}: {_as_heard(line['text'])}"
            for line in self.transcript()
        ]
        if not lines:
            return voice_interview_kickoff(
                self.first_name, self.language, detected_tools=self.detected_tools
            )
        name = f" Their first name is {self.first_name}." if self.first_name else ""
        tools = (
            f" Tools detected from their connected inbox: {', '.join(self.detected_tools)}."
            if self.detected_tools
            else ""
        )
        return (
            SERVER_NOTE
            + "The call's connection dropped for a moment and is back."
            + f" The call started in {language_name(self.language)}."
            + name
            + tools
            + " The conversation so far:\n"
            + "\n".join(lines)
            + "\nDo not greet again. Say in a few words that you're back, then "
            "carry on from where the conversation stopped."
        )

    def transcript(self) -> list[dict[str, str]]:
        """The call as heard live: Otto's turns and the person's captions."""
        lines: list[dict[str, str]] = []

        def heard_after(index: int) -> None:
            for turn in self.user_turns:
                if turn.after == index:
                    lines.append({"who": "user", "text": turn.text})

        heard_after(-1)
        for turn in self.turns:
            if turn.text:
                lines.append({"who": "otto", "text": turn.text})
            heard_after(turn.index)
        if self.cur.text.strip():
            lines.append({"who": "otto", "text": self.cur.text.strip()})
        if self.user_buf.strip():
            lines.append({"who": "user", "text": self.user_buf.strip()})
        return lines

    async def on_event(self, event: VendorEvent) -> None:
        now = self.clock()
        match event:
            case Usage():
                await self.meter.live_usage(
                    event, sent_samples=self.forwarded, received_samples=self.agent_out
                )
                if self.meter.over_cap:
                    self.end("spend_cap")
            case GoingAway(time_left=time_left):
                self.vendor_notice = True
                logger.info(
                    f"Voice call {self.call_id}: vendor going away in "
                    f"{time_left or 'an unknown time'}"
                )
            case ToolCall():
                await self.on_tool_call(event)
            case UserText(text=text):
                await self.on_user_text(text, now)
            case AgentText(text=text):
                if text.strip():
                    await self._turn_begins(now)
                self.cur.text += text
                await self.send_json({"type": "agent_text", "text": text})
            case Interrupted():
                self.cur.interrupted = True
                self.playout_end = now
                self._flush()
                await self.send_json({"type": "interrupted"})
            case AgentAudio(pcm=pcm):
                await self.on_agent_audio(pcm, now)
            case TurnComplete():
                await self.on_turn_complete()

    async def on_agent_audio(self, pcm: bytes, now: float) -> None:
        await self._turn_begins(now)
        turn = self.cur
        if turn.first_audio is None:
            turn.first_audio = now
            if self.first_audio_s is None:
                self.first_audio_s = now - self.started
                FIRST_AUDIO_SECONDS.observe(self.first_audio_s)
                self.probe_from = now + self.timing.echo_probe_skip_s
            if self.last_heard is not None:
                REPLY_SECONDS.observe(now - self.last_heard)
                self.last_heard = None
            if (
                self.turns
                and self.classifier is not None
                and not self.wrapping
                and self.user_buf.strip()
            ):
                self.spawn(
                    self.classify_soon(len(self.turns), self.turns[-1].text),
                    "scope_trigger",
                )
        self.generating = True
        samples = len(pcm) // 2
        self.agent_out += samples
        seconds = samples / OUT_RATE
        turn.audio_s += seconds
        turn.last_audio = now
        self.playout_end = max(self.playout_end, now) + seconds
        if self.audio is not None:
            await self.audio.play(pcm)

    def _flush(self) -> None:
        """Drop what Otto has not said yet in the room."""
        if self.audio is not None:
            self.audio.flush()

    async def _turn_begins(self, now: float) -> None:
        """Note that Otto's turn has begun, at its first audio, words or tool
        call: an overheard stretch is judged now. One begun with nothing heard
        from the person since his last, and nothing from the relay to prompt
        it, is counted as unprompted."""
        turn = self.cur
        if turn.began:
            return
        turn.began = True
        await self._judge_overheard()
        if not self.turns or self.prompted or not self.answer.silent:
            return
        UNPROMPTED_TURNS.inc()
        opened = self.answer.played_at
        since = "" if opened is None else f", {now - opened:.1f}s after his last played"
        logger.info(
            f"Voice call {self.call_id}: Otto began turn {len(self.turns)} "
            f"unprompted{since}"
        )

    def _otto_speaking(self) -> bool:
        """Whether Otto has spoken in a turn not yet over."""
        return bool(self.cur.text.strip()) or self.cur.first_audio is not None

    async def on_tool_call(self, event: ToolCall) -> None:
        """Answer Otto's tool calls, in the order he made them. The end tool
        is accepted only once the person has answered (``end_tool``); each
        call logs its line. A round refused in a turn that already had one
        refused counts as one of his turns, and ends the call at the turn
        cap."""
        now = self.clock()
        speaking = self._otto_speaking()
        refused_before = self.cur.end_refused
        # An overheard stretch is judged before the call is: what an echo made
        # count as an answer is not one.
        await self._turn_begins(now)
        lines = [self._take_tool_call(call, now, speaking) for call in event.calls]
        results = [
            ToolResult(
                call_id=call.call_id,
                name=call.name,
                response=response_for(line.outcome),
            )
            for call, line in zip(event.calls, lines, strict=True)
        ]
        reached = await self._vendor_call(
            "tool results", lambda live: live.send_tool_results(results)
        )
        # The answer starts Otto's next words.
        self.prompted = True
        for line in lines:
            END_TOOL_CALLS.labels(outcome=line.outcome).inc()
            logger.info(line.describe(reached=reached))
        if refused_before and any(
            line.outcome == "refused_unanswered" for line in lines
        ):
            self.refused_rounds += 1
            if self._turns_used() >= self.caps.max_agent_turns:
                self.end("turn_cap")

    def _turns_used(self) -> int:
        """Otto's completed turns, and the end-tool rounds refused again
        within a turn, each counted as one."""
        return len(self.turns) + self.refused_rounds

    def _take_tool_call(
        self, call: FunctionCall, now: float, speaking: bool
    ) -> ToolCallLine:
        """Judge one tool call and act on it: an accepted end tool marks the
        call finishing, and nothing of a refused one is kept."""
        name = safe_name(call.name)
        nth = self.tool_calls[name] = self.tool_calls.get(name, 0) + 1
        turn = self.cur
        outcome = judge(
            call.name,
            finishing=self.finish_called,
            answer=self.answer,
            turn_audio_s=turn.audio_s,
            turn_text=turn.text,
            refused_this_turn=turn.end_refused,
        )
        first_task = " ".join(str(call.args.get(END_SIGNAL_FIRST_TASK, "")).split())
        if outcome != "unknown_tool":
            self.end_tool.calls += 1
        if outcome == "refused_unanswered":
            self.end_tool.refused += 1
            turn.end_refused = True
        if outcome == "accepted":
            self.finish_called = True
            self.finish_at = now
            self.end_tool.accepted_at_s = round(self.elapsed(), 1)
        if outcome in ("accepted", "repeat") and first_task:
            self.first_task = first_task[:MAX_FIRST_TASK_CHARS]
        opened = self.answer.played_at
        return ToolCallLine(
            call_id=self.call_id,
            name=name,
            nth=nth,
            outcome=outcome,
            turns=len(self.turns),
            otto_speaking=speaking,
            turn_audio_s=round(turn.audio_s, 1),
            since_played_s=None if opened is None else round(now - opened, 1),
            speech_s=round(self.answer.speech_s, 2),
            caption_chars=self.answer.caption_chars,
            first_task_chars=len(first_task) if first_task else None,
            arg_names=arg_names(call.args) if outcome == "unknown_tool" else (),
        )

    async def on_turn_complete(self) -> None:
        # What the person says next answers this turn, once it has played and
        # its echo can no longer come back.
        played = max(self.clock(), self.playout_end)
        self.answer.reopen(played + self.timing.echo_tail_s, played=played)
        self.prompted = False
        # The person's words from here on answer this turn: a stretch whose
        # caption came late is no longer judged.
        self.late = None
        if self.duplex == "probing" and self.probe_ends is None:
            self.probe_ends = played + self.timing.echo_tail_s
        turn = self.cur
        turn.index = len(self.turns)
        turn.text = turn.text.strip()
        self.turns.append(turn)
        if spoken_language(turn.text) not in (None, self.language):
            self.off_language_turns += 1
        self.cur = AgentTurn()
        self.generating = False
        await self.send_json(
            {
                "type": "turn_complete",
                "turn": turn.index,
                "turns_left": max(0, self.caps.max_agent_turns - self._turns_used()),
            }
        )
        heard = self.user_buf.strip()
        self.user_buf = ""
        if heard:
            self.user_turns.append(UserTurn(after=turn.index - 1, text=heard))
            self._read_details_soon()
        self.turn_marks.append(
            TurnMark(index=turn.index, at=self.received, text=turn.text)
        )
        await self.store.record(turns=[mark.model_dump() for mark in self.turn_marks])

        spoke_at = turn.first_audio
        if self.wrapping:
            if spoke_at is not None and spoke_at >= self.wrap_started:
                self.end(self.wrapping)
            return
        # The goodbye is what Otto says after the end tool, in the turn he
        # called it in or the next.
        if (
            self.finish_called
            and turn.last_audio is not None
            and turn.last_audio >= self.finish_at
            and not turn.interrupted
        ):
            self.end("finished")
            return
        if self._turns_used() >= self.caps.max_agent_turns:
            self.end("turn_cap")
            return
        if self._turns_used() >= self.caps.max_agent_turns - self.caps.soft_wrap_turns:
            await self.nudge("turns")

    # --- the controls -----------------------------------------------------

    async def watchdog(self) -> None:
        tick = self.timing.tick_s
        last = self.clock()
        next_end_check = last
        next_refresh = last + LIVE_CALL_REFRESH_S
        next_checkpoint = last + self.timing.checkpoint_s
        while not self.ended.is_set():
            await asyncio.sleep(tick)
            now = self.clock()
            gap, last = now - last, now
            elapsed = self.elapsed()
            if elapsed >= self.caps.max_call_s:
                self.end("wall_clock")
                return
            # The nudge is sent off the watchdog, which enforces every limit.
            if (
                elapsed >= self.caps.max_call_s - self.caps.soft_wrap_s
                and self._claim_nudge("time")
            ):
                self.spawn(self._send_nudge("time"), "time_nudge")
            # Quiet counts only while the browser is attached, the person's
            # microphone reaches the relay with its audio flowing, and Otto's
            # speech has played out.
            if (
                now >= self.playout_end
                and self.detached_at is None
                and self.away_since is None
                and not self.stalled
            ):
                self.quiet_s += gap
            if self.quiet_s >= self.caps.idle_s:
                self.end("idle")
                return
            if self.wrapping and now > self.wrap_deadline:
                self.end(self.wrapping)
                return
            if self.finish_called and now > self.finish_at + self.timing.finish_grace_s:
                self.end("finished")
                return
            if (
                self.detached_at is not None
                and now - self.detached_at > self.timing.reattach_s
            ):
                self.end("client_gone")
                return
            # The person's microphone out of the room as long as a socket may
            # be away: LiveKit's own reconnect did not bring it back.
            if (
                self.away_since is not None
                and now - self.away_since > self.timing.reattach_s
            ):
                self.end("client_gone")
                return
            if now >= next_end_check:
                next_end_check = now + self.timing.end_flag_poll_s
                if await self.store.end_requested():
                    self.end("superseded")
                    return
            if now >= next_refresh:
                next_refresh = now + LIVE_CALL_REFRESH_S
                await self.store.refresh_live(time.time())
            if self.recording is not None and now >= next_checkpoint:
                next_checkpoint = now + self.timing.checkpoint_s
                self.recording.checkpoint_soon()
            # The probe decides when Otto's first turn has played out, whether
            # or not a microphone frame comes then.
            if (
                self.duplex == "probing"
                and self.probe_ends is not None
                and now >= self.probe_ends
            ):
                await self._decide_duplex()

    def _claim_nudge(self, kind: str) -> bool:
        """Whether *kind*'s nudge is still to send; it is sent once a call."""
        if kind in self.nudged or self.wrapping:
            return False
        self.nudged.add(kind)
        return True

    async def _send_nudge(self, kind: str) -> None:
        self.prompted = True
        await self._vendor_call(
            f"{kind} nudge",
            lambda live: live.send_note(NUDGES[kind], turn_complete=False),
        )

    async def nudge(self, kind: str) -> None:
        if self._claim_nudge(kind):
            await self._send_nudge(kind)

    async def classify_soon(self, answering: int, before: str) -> None:
        """Label the person's turn as soon as Otto starts answering it.

        By Otto's first audio the vendor has closed the person's turn; the
        short wait lets its last caption land.
        """
        await asyncio.sleep(self.timing.scope_settle_s)
        if len(self.turns) == answering:
            text = self.user_buf.strip()
        else:
            text = next(
                (t.text for t in self.user_turns if t.after == answering - 1), ""
            )
        if text and not self.wrapping and not self.ended.is_set():
            self.scope_queue.put_nowait((before, text))

    async def scope_worker(self, classifier: ScopeClassifier) -> None:
        while not self.ended.is_set():
            before, user = await self.scope_queue.get()
            try:
                judgement = await bounded(
                    classifier(before=before, user=user),
                    timeout=self.timing.scope_timeout_s,
                )
            except Exception:
                # Fail open: the caps still bound a call nobody could judge.
                logger.warning(
                    f"Voice call {self.call_id}: a turn was not judged", exc_info=True
                )
                continue
            await self.meter.classifier_usage(
                tokens_in=judgement.tokens_in, tokens_out=judgement.tokens_out
            )
            if self.meter.over_cap:
                self.end("spend_cap")
                return
            if judgement.label is None:
                continue
            self.labels.append(judgement.label)
            if (
                scope_verdict(self.labels) == "scope"
                and not self.wrapping
                and not self.ended.is_set()
            ):
                await self.wrap_up("scope")

    def _read_details_soon(self) -> None:
        """Read the person's details beside the call, never in its way: one
        read at a time, the latest turn's next, and any that fails dropped."""
        if self.details_reader is None or self.ended.is_set():
            return
        if self._details_task is not None and not self._details_task.done():
            self._details_again = True
            return
        self._details_task = self.spawn(
            self._read_details(self.details_reader), "details"
        )

    def conversation(self) -> list[tuple[str, str]]:
        """The call so far from its captions, Otto's turns and the person's
        in order."""
        return [(line["who"], line["text"]) for line in self.transcript()]

    async def _read_details(self, reader: DetailsReader) -> None:
        while True:
            self._details_again = False
            try:
                read = await bounded(
                    reader(self.conversation(), rows_of(self.details)),
                    timeout=self.timing.details_timeout_s,
                )
            except Exception as error:
                logger.info(
                    f"Voice call {self.call_id}: details not read: "
                    f"{type(error).__name__}"
                )
                read = None
            if read is not None:
                await self.meter.details_usage(
                    tokens_in=read.tokens_in, tokens_out=read.tokens_out
                )
                if self.meter.over_cap:
                    self.end("spend_cap")
                    return
                if read.details is not None and rows_text(rows_of(read.details)):
                    self.details = read.details
                if read.details is not None and not self.ended.is_set():
                    await self.send_json(
                        {"type": "details", "details": read.details.model_dump()}
                    )
            if not self._details_again or self.ended.is_set():
                return

    async def wrap_up(self, reason: EndReason) -> None:
        """Have Otto say goodbye, then end the call with *reason*."""
        self.wrapping = reason
        self.wrap_started = self.clock()
        self.wrap_deadline = self.wrap_started + self.timing.wrap_grace_s
        logger.info(f"Voice call {self.call_id}: wrapping up ({reason})")
        self.prompted = True
        await self.send_json({"type": "wrap_up", "reason": reason})
        spoken = await self._vendor_call(
            "goodbye", lambda live: live.end_audio_stream()
        ) and await self._vendor_call(
            "goodbye", lambda live: live.send_note(GOODBYES[reason], turn_complete=True)
        )
        if not spoken:
            self.end(reason)


def _as_heard(text: str) -> str:
    """Words from the call, made unable to pass as a server note."""
    return text.replace("[", "(").replace("]", ")")


def _heard_over_and_clear(stretch: Overheard) -> str:
    """The seconds of an overheard stretch's speech heard over Otto and in
    the clear, for a log line; none of its words."""
    return f"{stretch.over_s:.2f}s over him, {stretch.clear_s:.2f}s clear"
