import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertDetail } from "@/app/api/__generated__/models/teamExpertDetail";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import type { UsedOfALimit } from "@/app/api/__generated__/models/usedOfALimit";
import {
  describeResetTime,
  msUntilSoonestReset,
  type SpendWindow,
} from "@/app/(platform)/experts/helpers";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { creditsToUsdLabel, formatMoney } from "@/lib/credits";
import { getTeamExpertsHref } from "@/services/experts/team-expert-href";

import { formatDay } from "@/services/experts/reader-dates";

interface ArrivalArgs {
  expert: Pick<
    TeamExpert,
    "name" | "created_at" | "created_by_user_id" | "source_template_id"
  >;
  userID: string | null;
  members: OrgMemberResponse[];
}

/** Who brought the expert to the team, and when. */
export function describeArrival({ expert, userID, members }: ArrivalArgs) {
  const verb = expert.source_template_id ? "hired" : "created";
  const date = formatDay(new Date(expert.created_at));
  if (expert.created_by_user_id && expert.created_by_user_id === userID) {
    return `You ${verb} ${expert.name} on ${date}.`;
  }
  const member = members.find(
    ({ user_id }) => user_id === expert.created_by_user_id,
  );
  const who = member?.name?.trim() || member?.email;
  return who
    ? `${who} ${verb} ${expert.name} on ${date}.`
    : `${verb === "hired" ? "Hired" : "Created"} on ${date}.`;
}

/** The one rule for when a limit is used up: from its last cent on. */
export function isLimitReached(used: number | null, limit: number | null) {
  return used !== null && limit !== null && used >= limit;
}

export const WEEKLY_BUDGET = "Weekly budget";

export interface LimitShown {
  name: string;
  value: string;
  /** What to count from zero again. Left out where nothing is counted: for one
   *  that isn't set, and for a day's or 5 hours' nothing was used of. The week's
   *  stays at zero too, as a pause it caused can outlast its count. */
  resets?: SpendWindow;
  /** Left out for one that isn't set, and while what is used isn't known. */
  meter?: { used: number; limit: number; period: string; isReached: boolean };
  /** Under the bar of one that is reached. */
  note?: string;
}

/** The four limits of an expert as the Limits tab lists them. */
export function describeLimits(
  budgets: NonNullable<TeamExpert["budgets"]>,
  used: TeamExpertLimitsUsed | null,
  askedAt: number,
): LimitShown[] {
  const { approval_threshold: threshold } = budgets;
  return [
    describeLimit(budgets.weekly, used?.weekly, askedAt, {
      name: WEEKLY_BUDGET,
      window: "week",
      within: "a week",
      period: "this week",
    }),
    describeLimit(budgets.daily, used?.daily, askedAt, {
      name: "Daily limit",
      window: "day",
      within: "a day",
      period: "today",
      startsAnewByItself: true,
    }),
    describeLimit(budgets.five_hour, used?.five_hour, askedAt, {
      name: "5-hour limit",
      window: "fivehour",
      within: "in 5 hours",
      period: "in this 5-hour window",
      startsAnewByItself: true,
    }),
    {
      name: "Approval needed",
      value:
        threshold === null
          ? "Never"
          : `Past ${formatMoney(threshold)} in a ${budgets.approval_window ?? "week"}`,
    },
  ];
}

function describeLimit(
  limit: number | null,
  counted: UsedOfALimit | undefined,
  askedAt: number,
  words: {
    name: string;
    window: SpendWindow;
    within: string;
    period: string;
    /** Not the week's: reaching it pauses the expert until somebody resumes. */
    startsAnewByItself?: boolean;
  },
): LimitShown {
  const { name, window, within, period } = words;
  if (limit === null) return { name, value: "No limit" };
  if (!counted || counted.used === null) {
    return {
      name,
      value: `${formatMoney(limit)} ${within}`,
      resets: window,
    };
  }
  const { used, from_zero_at } = counted;
  const isReached = isLimitReached(used, limit);
  return {
    name,
    value: `${formatMoney(used)} of ${formatMoney(limit)}`,
    resets: used > 0 || window === "week" ? window : undefined,
    meter: { used, limit, period, isReached },
    note:
      words.startsAnewByItself && isReached
        ? describeFromZero(from_zero_at, new Date(askedAt))
        : undefined,
  };
}

/** Nothing once that has passed: the page then still shows what was counted
 *  before. */
function describeFromZero(at: Date | string, now: Date) {
  const when = describeResetTime(at, now);
  return when ? `Counts from zero again ${when}.` : undefined;
}

/** The next moments that change what the page says of an expert read at
 *  `readAt`: the end of the week, which the cover and the Overview count, that of
 *  the day or the 5 hours of a limit that is set, and, under a limit that is
 *  reached, the reader's own midnight, which turns "tomorrow" into today. */
function momentsThatChangeIt(detail: TeamExpertDetail | null, readAt: number) {
  const budgets = detail?.expert.budgets;
  const used = detail?.limits_used;
  if (!budgets || !used) return [];
  const saysWhen = describeLimits(budgets, used, readAt).some(
    ({ note }) => note,
  );
  const midnight = new Date(readAt);
  midnight.setHours(24, 0, 0, 0);
  return [
    used.weekly.from_zero_at,
    budgets.daily === null ? null : used.daily.from_zero_at,
    budgets.five_hour === null ? null : used.five_hour.from_zero_at,
    saysWhen ? midnight : null,
  ].flatMap((at) => (at ? [new Date(at)] : []));
}

/** How long until the page should read the expert again. */
export function msUntilItChanges(
  detail: TeamExpertDetail | null,
  readAt: number,
) {
  return msUntilSoonestReset(momentsThatChangeIt(detail, readAt));
}

/** Whether one of those moments has passed since it was read. */
export function hasChangedSince(
  detail: TeamExpertDetail | null,
  readAt: number,
  now = Date.now(),
) {
  return momentsThatChangeIt(detail, readAt).some(
    (at) => at.getTime() > readAt && at.getTime() <= now,
  );
}

/** The Overview's tile about the week's money. */
export function describeSpentTile(
  budgets: TeamExpert["budgets"],
  used: TeamExpertLimitsUsed | null,
) {
  const spent = used?.weekly.used ?? null;
  if (!budgets || spent === null)
    return { value: null, detail: "Couldn't load" };
  const { weekly } = budgets;
  const isReached = isLimitReached(spent, weekly);
  return {
    // Like the cover above the tile, without ".00". The limits keep their cents.
    value: creditsToUsdLabel(spent),
    // It pauses the expert.
    isWarning: isReached,
    detail:
      weekly === null
        ? "No weekly budget"
        : isReached
          ? "The whole weekly budget"
          : `Of a weekly budget of ${creditsToUsdLabel(weekly)}`,
  };
}

export function describeSharedLimits(teamName: string, memberCount: number) {
  const team = nameInSentence(teamName);
  return memberCount > 1
    ? `For workflow runs and paid tools. All ${memberCount} members of ${team} share these limits.`
    : `For workflow runs and paid tools. Everyone in ${team} shares these limits.`;
}

interface OutsideArgs {
  name: string;
  teamName: string;
  isPaused: boolean;
  canStop: boolean;
  /** Null when they aren't known. */
  managers: string | null;
}

/** What somebody who isn't in the team may do. Without a detail there is
 *  nothing but to join it. */
export function describeOutside({
  name,
  teamName,
  isPaused,
  canStop,
  managers,
}: OutsideArgs) {
  const team = nameInSentence(teamName);
  if (!canStop) {
    return { title: `Join ${team} to see what ${name} does.`, detail: null };
  }
  const pause = `A pause stops ${name} for everyone in ${team}. Work already running goes on.`;
  return {
    title: `You're not in ${team}, so you can pause or fire its experts and nothing more.`,
    detail: isPaused
      ? describePause(name, managers)
      : withWhoResumes(pause, name, managers),
  };
}

/** Experts, or the team for somebody from outside it: they don't see its experts
 *  there. */
export function getWayBack(team: TeamResponse | null, isInTeam: boolean) {
  return team !== null && !isInTeam
    ? { team, href: getTeamExpertsHref(team.id) }
    : { team: null, href: "/experts" };
}

/** For somebody who can't resume it. */
export function describePause(name: string, managers: string | null) {
  return withWhoResumes(`${name} is paused.`, name, managers);
}

/** The same for its money. */
export function describeWaiting(name: string, managers: string | null) {
  const state = `${name} needs approval to spend more.`;
  return managers ? `${state} ${managers} can approve more.` : state;
}

function withWhoResumes(state: string, name: string, managers: string | null) {
  return managers ? `${state} ${managers} can resume ${name}.` : state;
}
