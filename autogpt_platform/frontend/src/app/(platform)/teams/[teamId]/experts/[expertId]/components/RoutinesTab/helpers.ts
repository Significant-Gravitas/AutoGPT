import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";

import { describeTimes } from "../../routine-times";

interface Args {
  routine: TeamExpertRoutine;
  /** Who is responsible: the reader, or a full name. Null when nobody is, or
   *  when the name isn't known. */
  who: "you" | { name: string } | null;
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
  expertName: string;
  isPaused: boolean;
}

/** The Overview's figure: how many are on and would run. One that ran its
 *  single time is done, and neither on nor off. */
export function describeRoutineTile({
  routines: all,
  expertName,
  isPaused,
}: TileArgs) {
  const routines = all.filter(({ ran_at }) => !ran_at);
  const enabled = routines.filter((routine) => routine.enabled);
  const stopped = enabled.filter(({ stopped_by }) => stopped_by).length;
  const off = routines.length - enabled.length;

  function getDetail() {
    if (isPaused) return `Nothing runs while ${expertName} is paused`;
    if (all.length === 0) return "None yet";
    if (routines.length === 0) return undefined;
    if (stopped > 0) {
      return stopped === 1 ? "1 isn't running" : `${stopped} aren't running`;
    }
    if (off === 0) return "All are on";
    return off === 1 ? "1 is switched off" : `${off} are switched off`;
  }

  return {
    value: `${enabled.length - stopped} on`,
    detail: getDetail(),
    isWarning: stopped > 0 && !isPaused,
  };
}
