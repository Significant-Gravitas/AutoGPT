"""Run the voice relay: ``poetry run voice-relay``.

Stock uvicorn answers SIGTERM by closing every open socket at once, which
would drop every call on each deploy. The relay drains instead: its first
SIGTERM fails readiness, refuses new calls with 1013, and lets live calls run
to their end (the call cap bounds each) and their post-call jobs finish, then
exits. Calls still open after ``VOICE_RELAY_DRAIN_MAX_S`` end with reason
``server_restart``; a post-call job still running at exit is left to another
pod's sweep. A second SIGTERM, or a SIGINT, exits at once.
"""

import asyncio
import logging
import signal
import socket
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from types import FrameType
from typing import Any, cast

import sentry_sdk
import uvicorn
from google.genai import Client

from backend.api.utils.cors import build_cors_params
from backend.app import run_processes
from backend.copilot.onboarding_interview_voice import (
    VOICE_INTERVIEW_END_TOOL,
    VOICE_INTERVIEW_END_TOOL_PARAMETERS,
    VOICE_INTERVIEW_PROMPT,
)
from backend.copilot.token_tracking import drain_pending_cost_logs
from backend.data import db, redis_client
from backend.data.onboarding import record_onboarding_voice_call
from backend.data.onboarding_interview_takes import end_take, settle_call_take
from backend.data.user import get_user_by_id
from backend.integrations.credential_scope import credential_scope
from backend.integrations.inbox_discovery.service import (
    get_detected_tool_display_names,
)
from backend.monitoring.instrumentation import start_metrics_server
from backend.util.process import AppProcess, freeze_startup_heap
from backend.util.settings import Settings
from backend.voice_relay import rooms, tokens
from backend.voice_relay.app import Relay, RelayDeps, create_app, first_name_of
from backend.voice_relay.config import (
    CAPS,
    LIVE_CALL_STALE_S,
    TRANSCRIBE_MODEL,
    WS_MAX_MESSAGE_BYTES,
    price_of,
)
from backend.voice_relay.details import GeminiDetailsReader
from backend.voice_relay.edge import LiveKitEdge
from backend.voice_relay.metering import warn_if_prices_out_of_date, watch_prices
from backend.voice_relay.names import GeminiNamesReader
from backend.voice_relay.postcall import GeminiTranscriber, PostCall
from backend.voice_relay.record import CloudRecordings
from backend.voice_relay.room_reaper import RoomReaper
from backend.voice_relay.scope import GeminiScopeClassifier
from backend.voice_relay.vendor import GeminiLive

logger = logging.getLogger(__name__)

# Once the drain limit has ended the calls left, how long their endings get.
SETTLE_S = 20.0
POLL_S = 0.2

END_TOOL_DESCRIPTION = (
    "End the call once they've agreed where their team would start, or "
    "corrected it. Call it, then say a short goodbye."
)


class DrainingServer(uvicorn.Server):
    """uvicorn, with SIGTERM draining live calls instead of dropping them."""

    def __init__(
        self,
        config: uvicorn.Config,
        *,
        relay: Relay,
        drain_max_s: float,
        settle_s: float = SETTLE_S,
    ) -> None:
        super().__init__(config)
        self.relay = relay
        self.drain_max_s = drain_max_s
        self.settle_s = settle_s
        self.drain_task: asyncio.Future | None = None

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        relay = self.relay
        if sig == signal.SIGTERM and not relay.draining and relay.loop is not None:
            relay.start_drain()
            logger.warning(f"SIGTERM: draining {len(relay.sessions)} live call(s)")
            relay.loop.call_soon_threadsafe(self._start_drain)
            return
        super().handle_exit(sig, frame)

    def _start_drain(self) -> None:
        self.drain_task = asyncio.ensure_future(self.drain())

    async def drain(self) -> None:
        relay = self.relay
        started = relay.drain_started or time.monotonic()
        # Busy counts calls still starting as well as live ones, and the
        # post-call jobs of calls that ended.
        while relay.busy and time.monotonic() - started < self.drain_max_s:
            await asyncio.sleep(POLL_S)
        for session in list(relay.sessions.values()):
            session.end("server_restart")
        settling = time.monotonic()
        while relay.busy and time.monotonic() - settling < self.settle_s:
            await asyncio.sleep(POLL_S)
        logger.warning(f"Drain done after {time.monotonic() - started:.1f}s")
        self.should_exit = True


@asynccontextmanager
async def production_deps() -> AsyncIterator[RelayDeps]:
    """The relay's services: Gemini, LiveKit, the database and Redis."""
    settings = Settings()
    model = settings.config.voice_interview_model
    # A call is priced as it runs, so a model with no price cannot take one.
    price_of(model)
    price_of(TRANSCRIBE_MODEL)
    warn_if_prices_out_of_date()
    if not settings.secrets.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    if not tokens.is_configured():
        raise RuntimeError(
            f"VOICE_RELAY_SIGNING_KEY is not set, or shorter than "
            f"{tokens.MIN_KEY_CHARS} characters"
        )
    edge, reaper = _livekit(settings)
    await db.connect()
    await redis_client.get_redis_async()
    drain_s = settings.config.voice_relay_drain_max_s
    # This process's name in the post-call claims: one per process, so a
    # restarted relay on the same host never mistakes its predecessor's claim
    # for its own.
    holder = f"{socket.gethostname()}:{uuid.uuid4().hex[:8]}"
    client = Client(api_key=settings.secrets.gemini_api_key)
    deps = RelayDeps(
        vendor=GeminiLive(
            client,
            model=model,
            voice=settings.config.voice_interview_voice,
            system_prompt=VOICE_INTERVIEW_PROMPT,
            tool_name=VOICE_INTERVIEW_END_TOOL,
            tool_description=END_TOOL_DESCRIPTION,
            tool_parameters=VOICE_INTERVIEW_END_TOOL_PARAMETERS,
        ),
        classifier=GeminiScopeClassifier(client),
        details_reader=GeminiDetailsReader(client),
        redis=redis_client.get_redis_async,
        account_name=_account_name,
        detected_tools=_detected_tools,
        record_call=record_onboarding_voice_call,
        record_take_end=end_take,
        live_model=model,
        max_concurrent=settings.config.voice_interview_max_concurrent,
        postcall=PostCall(
            redis=redis_client.get_redis_async,
            recordings=CloudRecordings(),
            transcriber=GeminiTranscriber(client),
            first_name=_first_name,
            details_reader=GeminiDetailsReader(client),
            names_reader=GeminiNamesReader(client),
            live_model=model,
            pod=holder,
            running_window_s=CAPS.max_call_s + drain_s + LIVE_CALL_STALE_S,
            settle_take=settle_call_take,
        ),
        spool_dir=settings.config.voice_interview_spool_dir,
        spool_stale_s=CAPS.max_call_s + drain_s,
        edge=edge,
        reaper=reaper,
    )
    # Startup's objects stay out of full collections, which would otherwise
    # pause every live call's event loop.
    freeze_startup_heap()
    price_watch = asyncio.create_task(watch_prices())
    try:
        yield deps
    finally:
        price_watch.cancel()
        await drain_pending_cost_logs()
        try:
            await reaper.aclose()
        except Exception:
            logger.warning("The LiveKit room service did not close", exc_info=True)
        try:
            await redis_client.disconnect_async()
        except Exception:
            logger.warning("Redis did not disconnect cleanly", exc_info=True)
        try:
            await db.disconnect()
        except Exception:
            logger.warning("The database did not disconnect cleanly", exc_info=True)


def _livekit(settings: Settings) -> tuple[LiveKitEdge, RoomReaper]:
    """The relay's way into call rooms, and what closes and sweeps them.

    Raises without a LiveKit project: a call's audio has no other way.
    """
    project = rooms.livekit_project(settings)
    if project is None:
        raise RuntimeError(
            "No LiveKit project for the voice calls' audio: set LIVEKIT_URL, "
            "LIVEKIT_API_KEY and LIVEKIT_API_SECRET"
        )
    exclusive = settings.config.voice_livekit_project_exclusive
    if exclusive:
        logger.info(
            "The LiveKit project is this deployment's alone: call rooms with no "
            "registry entry are adopted and closed"
        )
    return LiveKitEdge(project), RoomReaper(
        project, redis=redis_client.get_redis_async, exclusive=exclusive
    )


async def _account_name(user_id: str) -> str | None:
    # The relay connects the database itself, as the REST API does.
    user = await get_user_by_id(user_id)
    return user.name


async def _detected_tools(user_id: str) -> list[str]:
    # A call names no organization, so these are their personal one's.
    with credential_scope(None):
        return await get_detected_tool_display_names(user_id)


async def _first_name(user_id: str) -> str | None:
    """The first name the transcription of a call is told the speaker has."""
    try:
        return first_name_of(await _account_name(user_id))
    except Exception:
        logger.info("Voice post-call: the account's name could not be read")
        return None


def strip_frame_locals(event: dict[str, Any], hint: dict[str, Any]) -> dict[str, Any]:
    """A Sentry event without its stack frames' local variables.

    The relay's frames, and the library frames under them, hold the content
    of calls, which stays out of error reports; the call id in the log
    message is what an investigation starts from.
    """
    for frames in _event_frames(event):
        for frame in frames:
            if isinstance(frame, dict):
                frame.pop("vars", None)
    return event


def _event_frames(event: dict[str, Any]) -> Iterator[list[Any]]:
    for section in ("exception", "threads"):
        for value in (event.get(section) or {}).get("values") or []:
            frames = (value.get("stacktrace") or {}).get("frames")
            if frames:
                yield frames
    frames = (event.get("stacktrace") or {}).get("frames")
    if frames:
        yield frames


def keep_frame_locals_out_of_sentry() -> None:
    """Send every Sentry event from this process without frame locals."""
    sentry_sdk.get_global_scope().add_event_processor(cast(Any, strip_frame_locals))


class VoiceRelay(AppProcess):
    # The REST API reads every flag a call needs, and names the call's
    # ending, which the start token carries to the call's record.
    reads_feature_flags = False

    def run(self) -> None:
        keep_frame_locals_out_of_sentry()
        config = Settings().config
        relay = Relay(
            max_calls=config.voice_relay_max_calls,
            origins=build_cors_params(
                config.backend_cors_allow_origins, config.app_env
            ),
        )
        app = create_app(relay, setup=production_deps)
        start_metrics_server(config.voice_relay_metrics_port)
        server = DrainingServer(
            uvicorn.Config(
                app,
                host=config.voice_relay_host,
                port=config.voice_relay_port,
                ws="websockets-sansio",
                ws_max_size=WS_MAX_MESSAGE_BYTES,
                ws_per_message_deflate=False,
                # The relay sits behind the load balancer the WebSocket API
                # does, which must be the side that closes an idle connection.
                timeout_keep_alive=config.server_keep_alive_timeout_seconds,
                log_config=None,
            ),
            relay=relay,
            drain_max_s=config.voice_relay_drain_max_s,
        )
        server.run()


def main() -> None:
    """Run the voice relay process."""
    run_processes(VoiceRelay())


if __name__ == "__main__":
    main()
