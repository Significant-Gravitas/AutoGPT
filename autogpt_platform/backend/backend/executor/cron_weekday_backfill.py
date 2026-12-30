"""Put stored cron schedules back on the weekdays their cron names.

Schedules are saved as Unix cron (0 or 7 = Sunday .. 6 = Saturday), but
APScheduler's ``CronTrigger.from_crontab`` reads the day-of-week field as
0 = Monday .. 6 = Sunday. APScheduler stores each job's built trigger, and only
creating or editing a schedule builds a new one, so two older builds are still
in ``apscheduler_jobs``:

- Before #13190 (2026-05-23) the cron went to ``from_crontab`` as it was, so a
  numeric weekday fires one day late: ``0 8 * * 2`` (Tuesday) runs on
  Wednesday, ``0 12 * * 0`` (Sunday) on Monday.
- From #13190 until #15321 (2026-11-17) the field was renumbered token by
  token. Plain days, lists and ranges came out right, but ``*/2``, ``0-7``,
  ``5-2/2`` and ``mon-fri/2`` fire on other days than the ones they name.

The job's kwargs still hold the cron its owner asked for, so the trigger is
rebuilt from that with ``validate_cron``, as a create or edit builds it today.
A trigger is replaced only when it is exactly what one of those older builds
made from the cron, in the trigger's own timezone, and fires on other weekdays
than today's build. Anything else is left alone, so a second run changes
nothing.

Only ``execute_graph`` and ``execute_copilot_turn`` jobs with a ``cron`` in
their kwargs are read: one-shots, interval jobs and system jobs never are.

A paused job stays paused. An active job keeps whichever comes first, the run
it has queued or the first run on the right weekday, so the repair costs nobody
a run; after that run the rebuilt trigger decides every later one.

Stop the scheduler before ``--apply``. When a job is due the scheduler loads
it, runs it, then saves the whole job it loaded matched by id alone, so a
legacy job loaded before the repair commits and saved after it puts the legacy
trigger back. A stopped scheduler misses no run: jobs coalesce and have no
misfire limit, so each one due meanwhile fires once when it starts again.

Each row is a compare-and-swap in its own transaction: a row rewritten or
paused since the scan is skipped and reported. After writing, the script waits
``--settle`` seconds and reads every repaired row again; a row that holds an
older build again is reported as reverted, not repaired. Either way the exit
code is 1: stop the scheduler if it is running, and run it again.

    uv run python -m backend.executor.cron_weekday_backfill            # dry run
    uv run python -m backend.executor.cron_weekday_backfill --apply

In a backend container, which has no uv, leave out ``uv run``.

Exit codes: 0 done, 1 some rows changed under the run (run again with the
scheduler stopped), 2 ``DIRECT_URL`` missing or the table not found.
"""

import argparse
import logging
import os
import pickle
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any

from apscheduler.triggers.cron import CronTrigger
from apscheduler.util import datetime_to_utc_timestamp
from pydantic import BaseModel
from sqlalchemy import MetaData, Table, and_, create_engine, select
from sqlalchemy.engine import Engine, Row
from sqlalchemy.exc import NoSuchTableError

from backend.util.cron import validate_cron

logger = logging.getLogger(__name__)

TABLE = "apscheduler_jobs"

# What user schedules run, as APScheduler stores a job's function. System jobs
# run other functions and are never read.
USER_SCHEDULE_FUNCS = frozenset(
    {
        "backend.executor.scheduler:execute_graph",
        "backend.executor.scheduler:execute_copilot_turn",
    }
)


class RepairReport(BaseModel):
    repaired: int = 0
    unreadable: int = 0
    skipped: int = 0
    reverted: int = 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the changes; without it the run only reports",
    )
    parser.add_argument(
        "--settle",
        type=float,
        default=10.0,
        metavar="SECONDS",
        help="how long --apply waits before reading the repaired rows again "
        "(default: %(default)s)",
    )
    args = parser.parse_args()
    # Imported here: scheduler pulls in the whole backend, and this module is
    # imported by tests that need none of it.
    from backend.executor.scheduler import _extract_schema_from_url

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    database_url = os.getenv("DIRECT_URL")
    if not database_url:
        logger.error("DIRECT_URL is not set")
        return 2

    schema, url = _extract_schema_from_url(database_url)
    engine = create_engine(url)
    try:
        report = repair_table(
            engine,
            MetaData(schema=schema),
            TABLE,
            apply=args.apply,
            now=datetime.now(timezone.utc),
            settle=lambda: time.sleep(args.settle),
        )
    except NoSuchTableError:
        logger.error(f"{TABLE} not found in schema '{schema}'; check DIRECT_URL")
        return 2
    finally:
        engine.dispose()

    verb = "repaired" if args.apply else "would repair"
    logger.info(
        f"{verb} {report.repaired} weekday trigger(s); "
        f"{report.unreadable} unreadable row(s) left alone"
    )
    if not args.apply and report.repaired:
        logger.info("re-run with --apply to write")
    if report.skipped:
        logger.warning(
            f"{report.skipped} row(s) changed under the scan and were NOT "
            "rewritten; re-run to pick them up"
        )
    if report.reverted:
        logger.warning(
            f"{report.reverted} repaired row(s) went back to an older build "
            "after the write: the scheduler saved a copy it had loaded "
            "before. Stop the scheduler and re-run"
        )
    if report.skipped or report.reverted:
        return 1
    return 0


def repair_table(
    engine: Engine,
    metadata: MetaData,
    tablename: str,
    *,
    apply: bool,
    now: datetime,
    settle: Callable[[], None] = lambda: None,
) -> RepairReport:
    table = Table(tablename, metadata, autoload_with=engine)
    with engine.begin() as connection:
        rows = list(
            connection.execute(
                select(table.c.id, table.c.job_state, table.c.next_run_time)
            )
        )

    report = RepairReport()
    written: list[str] = []
    for row in rows:
        try:
            state = pickle.loads(row.job_state)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as e:
            # The jobstore parks what it cannot restore; that is not this repair.
            logger.warning(f"{tablename}: {row.id} is unreadable ({e})")
            report.unreadable += 1
            continue

        new_state = repaired_state(state, now=now)
        if new_state is None:
            continue
        paused = row.next_run_time is None
        logger.info(f"{tablename}: {row.id} {_describe(state, new_state, paused)}")
        if apply and not _write(engine, table, row, new_state):
            report.skipped += 1
            logger.warning(
                f"{tablename}: {row.id} changed under the scan; left alone, "
                "re-run to pick it up"
            )
            continue
        if apply:
            written.append(row.id)
        report.repaired += 1

    logger.info(f"{tablename}: {len(rows)} row(s) scanned")
    if written:
        settle()
        for job_id in _reverted(engine, table, written, now=now):
            logger.warning(
                f"{tablename}: {job_id} holds an older build again; the "
                "scheduler saved a copy it loaded before the repair"
            )
            report.repaired -= 1
            report.reverted += 1
    return report


def _reverted(
    engine: Engine, table: Table, job_ids: list[str], *, now: datetime
) -> list[str]:
    """The rows among *job_ids* that hold a trigger this repair would replace
    again. A row deleted, or saved again with its repaired trigger, is not."""
    with engine.begin() as connection:
        rows = connection.execute(
            select(table.c.id, table.c.job_state).where(table.c.id.in_(job_ids))
        )
        states = {row.id: row.job_state for row in rows}
    reverted = []
    for job_id in job_ids:
        if job_id not in states:
            continue
        try:
            state = pickle.loads(states[job_id])
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            continue
        if repaired_state(state, now=now) is not None:
            reverted.append(job_id)
    return reverted


def repaired_state(state: dict[str, Any], *, now: datetime) -> dict[str, Any] | None:
    """The job state with its trigger rebuilt, or None to leave the row alone."""
    kwargs = state.get("kwargs")
    stored = state.get("trigger")
    if (
        state.get("func") not in USER_SCHEDULE_FUNCS
        or not isinstance(stored, CronTrigger)
        or not isinstance(kwargs, dict)
        or not isinstance(kwargs.get("cron"), str)
    ):
        return None

    corrected = corrected_trigger(kwargs["cron"], stored)
    if corrected is None:
        return None

    pending = state.get("next_run_time")
    # A paused job has no queued run, in the column or in the pickle, and must
    # keep none or it would resume. A row the jobstore parked keeps its run in
    # the pickle alone; the column still decides whether it is due.
    upcoming = corrected.get_next_fire_time(None, now)
    if pending is None:
        next_run_time = None
    elif upcoming is None:
        next_run_time = pending
    else:
        next_run_time = min(pending, upcoming)
    return {**state, "trigger": corrected, "next_run_time": next_run_time}


def corrected_trigger(cron: str, stored: CronTrigger) -> CronTrigger | None:
    """The trigger today's code builds for *cron*, when *stored* is the one an
    older build made from it and the two fire on different weekdays."""
    tz = stored.timezone
    if tz is None:
        return None
    try:
        current = validate_cron(cron, tz)
    except ValueError:
        return None
    current_days = _weekdays(current)
    for build in LEGACY_BUILDS:
        legacy = _built(build, cron, tz)
        if (
            legacy is not None
            and _same_build(stored, legacy)
            and _weekdays(legacy) != current_days
        ):
            return current
    return None


def _built(
    build: Callable[[str, tzinfo], CronTrigger], cron: str, tz: tzinfo
) -> CronTrigger | None:
    try:
        return build(cron, tz)
    except ValueError:
        return None


def _same_build(stored: CronTrigger, built: CronTrigger) -> bool:
    return (
        [str(field) for field in stored.fields]
        == [str(field) for field in built.fields]
        and str(stored.timezone) == str(built.timezone)
        and stored.start_date == built.start_date
        and stored.end_date == built.end_date
        and stored.jitter == built.jitter
    )


# 2024-01-01 was a Monday, APScheduler's day 0.
_A_MONDAY = datetime(2024, 1, 1)


def _weekdays(trigger: CronTrigger) -> frozenset[int]:
    """The APScheduler weekdays (0 = Monday) *trigger* can fire on.

    Compared as days, not as text: ``from_crontab("... mon-fri")`` and
    today's ``0,1,2,3,4`` fire alike."""
    field = trigger.fields[CronTrigger.FIELD_NAMES.index("day_of_week")]
    return frozenset(
        day
        for day in range(7)
        if field.get_next_value(_A_MONDAY + timedelta(days=day)) == day
    )


# ---- The builds the scheduler used before today's ``validate_cron`` ----


def _build_before_may_2026(cron: str, tz: tzinfo) -> CronTrigger:
    """Before #13190: the Unix cron, read in APScheduler's numbering."""
    return CronTrigger.from_crontab(cron, timezone=tz)


def _build_may_to_november_2026(cron: str, tz: tzinfo) -> CronTrigger:
    """#13190 to #15321: each day-of-week token renumbered on its own."""
    return CronTrigger.from_crontab(_may_2026_normalize(cron), timezone=tz)


LEGACY_BUILDS: tuple[Callable[[str, tzinfo], CronTrigger], ...] = (
    _build_before_may_2026,
    _build_may_to_november_2026,
)


def _may_2026_normalize(cron: str) -> str:
    """``_normalize_cron_day_of_week`` as #13190 wrote it (unchanged until
    #15321): kept only to recognize the triggers it built."""
    parts = cron.split()
    if len(parts) != 5:
        return cron
    dow = parts[4]
    if dow in ("*", "?") or not any(char.isdigit() for char in dow):
        return cron
    parts[4] = ",".join(_may_2026_token(token) for token in dow.split(","))
    return " ".join(parts)


def _may_2026_token(token: str) -> str:
    if "/" in token:
        body, step = token.split("/", 1)
    else:
        body, step = token, None

    if body in ("*", "?"):
        result = body
    elif "-" in body:
        start, end = body.split("-", 1)
        if start.isdigit() and end.isdigit():
            start_aps = (int(start) - 1) % 7
            end_aps = (int(end) - 1) % 7
            if start_aps > end_aps:
                tail = f"/{step}" if step else ""
                return f"{start_aps}-6{tail},0-{end_aps}{tail}"
            result = f"{start_aps}-{end_aps}"
        else:
            result = f"{start}-{end}"
    elif body.isdigit():
        result = str((int(body) - 1) % 7)
    else:
        result = body

    return f"{result}/{step}" if step else result


# ---- Writing ----


def _write(engine: Engine, table: Table, row: Row, state: dict[str, Any]) -> bool:
    """Rewrite the row only if it still holds what the scan read. Pausing or
    parking a job changes only the column, so whether it is paused is matched
    too. A paused or parked row stays so: its column stays empty."""
    paused = row.next_run_time is None
    unchanged = and_(
        table.c.id == row.id,
        table.c.job_state == row.job_state,
        (
            table.c.next_run_time.is_(None)
            if paused
            else table.c.next_run_time.is_not(None)
        ),
    )
    column = None if paused else datetime_to_utc_timestamp(state["next_run_time"])
    with engine.begin() as connection:
        result = connection.execute(
            table.update()
            .where(unchanged)
            .values(
                job_state=pickle.dumps(state, pickle.HIGHEST_PROTOCOL),
                next_run_time=column,
            )
        )
    return result.rowcount == 1


def _describe(before: dict[str, Any], after: dict[str, Any], paused: bool) -> str:
    was = "paused" if paused else _when(before.get("next_run_time"))
    now = "paused" if paused else _when(after.get("next_run_time"))
    return (
        f"cron '{before['kwargs']['cron']}' ({before['trigger'].timezone}): "
        f"next run {was} -> {now}"
    )


def _when(value: datetime | None) -> str:
    return value.strftime("%a %Y-%m-%d %H:%M %Z") if value else "none"


if __name__ == "__main__":
    sys.exit(main())
