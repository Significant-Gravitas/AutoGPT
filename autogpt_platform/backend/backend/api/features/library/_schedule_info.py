import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

from backend.api.features.schedule_visibility import as_they_run
from backend.util.clients import get_scheduler_client
from backend.util.settings import Settings

from .model import ScheduleInfo

logger = logging.getLogger(__name__)
ScheduleScopeKey = tuple[str, int, str | None, str | None]
settings = Settings()


async def _fetch_schedule_info(
    user_id: str,
    graph_id: Optional[str] = None,
    *,
    exact_scope: bool = False,
) -> ScheduleInfo:
    """Fetch each graph's earliest next-run time: keyed by graph ID, or with
    *exact_scope* by (graph ID, version, organization, team).

    When ``graph_id`` is provided, narrow the scheduler query to that graph.

    Schedule badges decorate library reads; they must never hold the read
    itself hostage. A slow or overloaded scheduler costs the badges after
    ``schedule_read_timeout_seconds``, not the page after the 300s RPC default,
    and marks them unavailable so the page doesn't read them as "no schedules".
    """
    try:
        next_runs = await asyncio.wait_for(
            _earliest_next_runs(user_id, graph_id, exact_scope=exact_scope),
            timeout=settings.config.schedule_read_timeout_seconds,
        )
        return ScheduleInfo(next_runs=next_runs)
    except asyncio.TimeoutError:
        logger.warning(
            "Scheduler did not answer within "
            f"{settings.config.schedule_read_timeout_seconds}s; library agents "
            "render with their schedules unavailable"
        )
        return ScheduleInfo(available=False)
    except Exception:
        logger.warning("Failed to fetch schedules for library agents", exc_info=True)
        return ScheduleInfo(available=False)


async def _earliest_next_runs(
    user_id: str, graph_id: Optional[str], *, exact_scope: bool = False
) -> dict[str | ScheduleScopeKey, str]:
    """Read from the schedule index, which keys by graph alone; list the
    schedules while it can't answer, or when *exact_scope* asks for each
    version and placement."""
    scheduler_client = get_scheduler_client()
    if not exact_scope:
        from_index = await scheduler_client.get_graph_schedule_next_runs(
            user_id=user_id, graph_id=graph_id
        )
        if from_index is not None:
            return {key: iso for key, iso in from_index.items()}
    schedules = await scheduler_client.get_graph_execution_schedules(
        graph_id=graph_id, user_id=user_id
    )
    if exact_scope:
        schedules = await as_they_run(schedules)
    earliest: dict[str | ScheduleScopeKey, tuple[datetime, str]] = {}
    for schedule in schedules:
        parsed = _parse_iso_datetime(schedule.next_run_time)
        if parsed is None:
            continue
        key: str | ScheduleScopeKey = (
            (
                schedule.graph_id,
                schedule.graph_version,
                schedule.organization_id or None,
                schedule.team_id,
            )
            if exact_scope
            else schedule.graph_id
        )
        current = earliest.get(key)
        if current is None or parsed < current[0]:
            earliest[key] = (parsed, schedule.next_run_time)
    return {key: iso for key, (_, iso) in earliest.items()}


def _parse_iso_datetime(value: str) -> Optional[datetime]:
    """Parse an ISO 8601 datetime, tolerating Z and naive UTC forms."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        logger.warning("Failed to parse schedule next_run_time: %s", value)
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed
