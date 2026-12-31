import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { CREDITS_PER_USD } from "@/lib/credits";
import { getTeamExpertsHref } from "@/services/experts/team-expert-href";

const TWO_WEEKS_MS = 14 * 24 * 60 * 60 * 1000;

/** "Thu, Dec 31" within two weeks of today, "Nov 12" past that, and with its
 *  year when that is another one. */
export function formatDay(date: Date, now = new Date()) {
  const isNear = Math.abs(date.getTime() - now.getTime()) < TWO_WEEKS_MS;
  return date.toLocaleDateString("en-US", {
    ...(isNear && { weekday: "short" }),
    month: "short",
    day: "numeric",
    ...(date.getFullYear() !== now.getFullYear() && { year: "numeric" }),
  });
}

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

/** Dollars with two places, as a limit is written. */
function formatMoney(credits: number) {
  return (credits / CREDITS_PER_USD).toLocaleString("en-US", {
    style: "currency",
    currency: "USD",
  });
}

/** The four limits of an expert as the Limits tab lists them. */
export function describeLimits(budgets: NonNullable<TeamExpert["budgets"]>) {
  const say = (limit: number | null, how: (money: string) => string) =>
    limit === null ? null : how(formatMoney(limit));
  return [
    {
      name: "Weekly budget",
      value: say(budgets.weekly, (money) => `${money} a week`) ?? "No limit",
    },
    {
      name: "Daily limit",
      value: say(budgets.daily, (money) => `${money} a day`) ?? "No limit",
    },
    {
      name: "5-hour limit",
      value:
        say(budgets.five_hour, (money) => `${money} in 5 hours`) ?? "No limit",
    },
    {
      name: "Approval needed",
      value:
        say(
          budgets.approval_threshold,
          (money) => `Past ${money} in a ${budgets.approval_window ?? "week"}`,
        ) ?? "Never",
    },
  ];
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
  const state = isPaused
    ? `${name} is paused.`
    : `A pause stops ${name} for everyone in ${team}. Work already running goes on.`;
  return {
    title: `You're not in ${team}, so you can pause or fire its experts and nothing more.`,
    detail: managers ? `${state} ${managers} can resume ${name}.` : state,
  };
}

/** Experts, or the team for somebody from outside it: they don't see its experts
 *  there. */
export function getWayBack(team: TeamResponse | null, isInTeam: boolean) {
  return team !== null && !isInTeam
    ? { team, href: getTeamExpertsHref(team.id) }
    : { team: null, href: "/experts" };
}
