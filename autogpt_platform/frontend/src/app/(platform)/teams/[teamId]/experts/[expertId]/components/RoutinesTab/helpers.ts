import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import type { StoppedPlan } from "@/services/org-team/plan-status";

import { describeTimes } from "../../routine-times";
import type { Named } from "../../useReader";

interface Args {
  routine: TeamExpertRoutine;
  /** Who is responsible: the reader, or a full name. Null when nobody is, or
   *  when the name isn't known. */
  who: Named | null;
  teamName: string;
  orgName: string;
  readerTimezone: string;
}

/** What the tab says about one routine, in its row and where it is opened. */
export function describeRoutine({
  routine,
  who,
  teamName,
  orgName,
  readerTimezone,
}: Args) {
  const { enabled, stopped_by, ran_at } = routine;
  const isStopped = enabled && Boolean(stopped_by);
  return {
    times: describeTimes(routine, readerTimezone),
    state: isStopped ? "Not running" : ran_at ? "Done" : enabled ? "On" : "Off",
    isStopped,
    /** Neither one that needs somebody first nor one that is done. */
    isSwitchable: !isStopped && !ran_at,
    /** After the times, in the row. */
    note: isStopped
      ? "Needs someone responsible"
      : enabled
        ? sayResponsible(who)
        : routine.asks.length > 0
          ? "Has a question first"
          : null,
    /** Where it is opened: why it doesn't run, or whose usage it runs on. */
    responsibility: isStopped
      ? sayWhyStopped(stopped_by, who, teamName)
      : enabled
        ? sayUsage(who, orgName)
        : null,
  };
}

export type RoutineWords = ReturnType<typeof describeRoutine>;

function sayResponsible(who: Args["who"]) {
  if (!who) return null;
  return who === "you"
    ? "You're responsible"
    : `${who.name.split(" ")[0]} is responsible`;
}

function sayUsage(who: Args["who"], orgName: string) {
  if (!who) return null;
  return who === "you"
    ? `You're responsible. It runs on your usage in ${orgName}.`
    : `${who.name} is responsible. It runs on their usage in ${orgName}.`;
}

function sayWhyStopped(
  reason: TeamExpertRoutine["stopped_by"],
  who: Args["who"],
  teamName: string,
) {
  if (reason !== "not_a_manager") {
    return "Nobody is responsible for it, so it doesn't run.";
  }
  const experts = `${nameInSentence(teamName)}'s experts`;
  // The members are still loading, or this one has left the organization.
  if (!who) {
    return `Whoever was responsible no longer manages ${experts}, so it doesn't run.`;
  }
  return who === "you"
    ? `You no longer manage ${experts}, so it doesn't run.`
    : `${who.name} no longer manages ${experts}, so it doesn't run.`;
}

interface TileArgs {
  routines: Pick<TeamExpertRoutine, "enabled" | "stopped_by" | "ran_at">[];
  /** See `sayNothingRuns`. */
  nothingRuns: string | null;
}

/** Why none of the routines runs now, or null. The plan comes first: resuming the
 *  expert wouldn't help while that is stopped. */
export function sayNothingRuns(
  { name, paused_at }: Pick<TeamExpert, "name" | "paused_at">,
  stoppedPlan: StoppedPlan | null,
  orgName: string,
) {
  if (stoppedPlan?.state === "ended") {
    return "Nothing runs until the plan is renewed";
  }
  if (stoppedPlan) return `Nothing runs until ${orgName} has a plan`;
  return paused_at === null ? null : `Nothing runs while ${name} is paused`;
}

/** The Overview's figure: how many are on and would run. One that ran its
 *  single time is done, and neither on nor off. The line under it is the first
 *  that applies. */
export function describeRoutineTile({ routines, nothingRuns }: TileArgs) {
  const done = routines.filter(({ ran_at }) => ran_at).length;
  const enabled = routines.filter(({ enabled, ran_at }) => enabled && !ran_at);
  const stopped = enabled.filter(({ stopped_by }) => stopped_by).length;
  const on = enabled.length - stopped;
  const off = routines.length - enabled.length - done;

  function getDetail() {
    if (nothingRuns) return nothingRuns;
    if (routines.length === 0) return "None yet";
    if (stopped > 0) {
      return stopped === 1 ? "1 isn't running" : `${stopped} aren't running`;
    }
    if (off > 0) {
      return off === 1 ? "1 is switched off" : `${off} are switched off`;
    }
    if (done > 0) return done === 1 ? "1 is done" : `${done} are done`;
    return "All are on";
  }

  return {
    value: on === 0 && routines.length > 0 ? "None on" : `${on} on`,
    detail: getDetail(),
    isWarning: stopped > 0 && nothingRuns === null,
  };
}

/** Whether it is another one than was seen, in anything that they agree to. Its
 *  version may not stand for whether it is on. */
export function tellApart(routine: TeamExpertRoutine) {
  return JSON.stringify([routine.version, tellStanding(routine)]);
}

/** Whether it runs, and who is responsible. */
export function tellStanding(routine: TeamExpertRoutine) {
  const { enabled, stopped_by = null, responsible_user_id = null } = routine;
  return JSON.stringify([enabled, stopped_by, responsible_user_id]);
}
