// Relative, type-only imports, like helpers.ts.
import type { ScheduleInfo } from "../../lib/api/expertActivity";
import type { Routine, RoutineRunStatus } from "../../lib/api/routines";
import type { PausedScheduledChat } from "../../lib/api/scheduledChats";
import { nextRunText } from "./helpers";

export const ADD_ROUTINE_TEXT = "Set up a routine to ";

const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

export interface RoutineRow {
  routine: Routine;
  /** Why a failure streak stopped it; null while it runs or is off. */
  pausedSummary: string | null;
  detail: string;
  /** When it runs, in words. */
  cadence: string;
}

interface RoutineRowsArgs {
  routines: Routine[];
  followups: ScheduleInfo[];
  paused: PausedScheduledChat[];
  /** The account's zone, which a routine's new jobs are set in; null until it loads. */
  accountZone?: string | null;
  /** The phone's zone; a cadence names its zone only when it differs. */
  phoneZone?: string | null;
  now?: Date;
}

export function routineRows({
  routines,
  followups,
  paused,
  accountZone = null,
  phoneZone = null,
  now = new Date(),
}: RoutineRowsArgs) {
  return routines.map((routine): RoutineRow => {
    const pausedSummary =
      routine.enabled
        ? (paused.find((chat) => chat.schedule_key === routine.id)?.summary ?? null)
        : null;
    return {
      routine,
      pausedSummary,
      detail: pausedSummary ?? stateText(routine, nextRun(routine.id, followups), now),
      cadence: cadenceText(routine, routineZone(routine, followups, accountZone, phoneZone)),
    };
  });
}

/**
 * A routine that is on runs on jobs that keep the zone they were set up in,
 * even after the account's changes, so that zone wins. One that is off gets
 * the account's, which its next jobs will use, whatever stray job is left.
 */
function routineZone(
  routine: Routine,
  followups: ScheduleInfo[],
  accountZone: string | null,
  phoneZone: string | null,
) {
  const job = routine.enabled
    ? followups.find((item) => item.routine_id === routine.id && item.timezone)
    : undefined;
  const zone = job?.timezone ?? accountZone;
  return zone && phoneZone ? scheduleZone(zone, phoneZone) : null;
}

/** A proposal that can't be switched on until its questions are answered in chat. */
export function needsAnswers(routine: Routine) {
  return routine.asks.length > 0 && !routine.customized;
}

function stateText(routine: Routine, next: string | null, now: Date) {
  if (routine.enabled) return next ? nextRunText(next, now) : "On";
  if (needsAnswers(routine)) return "Off · needs a few answers";
  return "Off";
}

function nextRun(routineID: string, followups: ScheduleInfo[]) {
  const times = followups
    .filter((job) => job.routine_id === routineID)
    .map((job) => job.next_run_time)
    .filter((time) => !Number.isNaN(new Date(time).getTime()))
    .sort((a, b) => new Date(a).getTime() - new Date(b).getTime());
  return times[0] ?? null;
}

/**
 * The zone a routine's repeating times are kept in, or null when the phone is
 * already in it. The server sets new jobs in the account's zone, or UTC before
 * one was chosen.
 */
export function scheduleZone(accountZone: string, phoneZone: string) {
  const zone = accountZone && accountZone !== "not-set" ? accountZone : "UTC";
  return zone === phoneZone ? null : zone;
}

/**
 * "Every day at 9:00 AM", "Weekdays at 8:30 AM and 1:00 PM", "Once, 3 Jan 9:00 AM".
 * Repeating times read in *zone* when given; a one-off is an instant, shown in the phone's.
 */
export function cadenceText(routine: Pick<Routine, "crons" | "run_at">, zone?: string | null) {
  if (routine.run_at) {
    const at = new Date(routine.run_at);
    if (Number.isNaN(at.getTime())) return "Once";
    const day = `${at.getDate()} ${at.toLocaleDateString([], { month: "short" })}`;
    return `Once, ${day} ${clock(at.getHours(), at.getMinutes())}`;
  }
  const parsed = routine.crons.map(parseDailyCron);
  if (parsed.length === 0 || parsed.some((cron) => cron === null)) {
    return "On a custom schedule";
  }
  const crons = parsed as DailyCron[];
  const days = new Set(crons.map((cron) => cron.days));
  if (days.size > 1) return "On a custom schedule";
  const times = crons.map((cron) => clock(cron.hour, cron.minute)).join(" and ");
  const cadence = `${daysText(crons[0].days)} at ${times}`;
  return zone ? `${cadence} (${zone})` : cadence;
}

interface DailyCron {
  minute: number;
  hour: number;
  days: string;
}

function parseDailyCron(cron: string): DailyCron | null {
  const [minute, hour, dayOfMonth, month, days, ...rest] = cron.trim().split(/\s+/);
  if (rest.length > 0 || dayOfMonth !== "*" || month !== "*") return null;
  if (!/^\d+$/.test(minute ?? "") || !/^\d+$/.test(hour ?? "")) return null;
  if (days !== "*" && days !== "1-5" && !/^[0-6]$/.test(days ?? "")) return null;
  return { minute: Number(minute), hour: Number(hour), days };
}

function daysText(days: string) {
  if (days === "*") return "Every day";
  if (days === "1-5") return "Weekdays";
  return `Every ${WEEKDAYS[Number(days)]}`;
}

function clock(hour: number, minute: number) {
  return new Date(2000, 0, 1, hour, minute).toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });
}

/** What "Edit routine" puts in the composer: the routine as it stands, then room to say what changes. */
export function editRoutineText(routine: Pick<Routine, "title" | "prompt" | "crons" | "run_at">) {
  const cadence = cadenceText(routine);
  const when = cadence === "On a custom schedule" ? "on a custom schedule" : lowerFirst(cadence);
  return `Change my “${routine.title}” routine. It runs ${when} and does this: ${routine.prompt.trim()}\n\nChange it to `;
}

/** What tapping the switch of a proposal with open questions puts in the composer. */
export function setUpRoutineText(routine: Pick<Routine, "title">) {
  return `Switch on my “${routine.title}” routine. `;
}

export const RUN_LABELS: Record<RoutineRunStatus, string> = {
  running: "Running",
  succeeded: "Succeeded",
  failed: "Failed",
};

function lowerFirst(text: string) {
  return text.charAt(0).toLowerCase() + text.slice(1);
}
