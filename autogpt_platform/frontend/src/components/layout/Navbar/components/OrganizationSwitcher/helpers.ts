import { formatTierLabel } from "@/app/(platform)/copilot/components/usageHelpers";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import {
  formatPlanDay,
  formatPlanWeekday,
} from "@/services/org-team/plan-status";
import type { Org } from "@/services/org-team/store";

export const JUST_YOU = "Personal · just you";

/** What the orange dot says, for those who can't see it. */
export const INVITATION_WAITS = "An invitation is waiting";

/** What someone is in the organization: "You're" and this. */
export function roleOf(member: OrgMemberResponse) {
  if (member.is_owner) return "the owner";
  if (member.is_admin && member.is_billing_manager) {
    return "an admin and billing manager";
  }
  if (member.is_admin) return "an admin";
  if (member.is_billing_manager) return "a billing manager";
  return "a member";
}

const LONGEST_NAME_ON_A_BUTTON = 16;

export function fitsOnButton(name: string) {
  return [...name].length <= LONGEST_NAME_ON_A_BUTTON;
}

// The number stays on its word's line.
export function membersText(count: number) {
  return count === 1 ? "1\u00a0member" : `${count}\u00a0members`;
}

interface Standing {
  plan: OrgPlanResponse | undefined;
  /** The plan's end while the server warns of it, which it tells every member. */
  endsSoonAt: Date | null;
  memberCount: number;
}

/** The menu's line: the plan and its seats, or its members for those the
 *  server doesn't tell of seats. */
export function planLine({ plan, endsSoonAt, memberCount }: Standing) {
  const { words, hasDay } = planWords(plan, endsSoonAt);
  // Seats of a plan that is over aren't paid for any more.
  const hasSeats =
    !hasDay &&
    plan?.state === "active" &&
    plan.seats != null &&
    plan.seats_in_use != null;
  return joined([
    words,
    hasSeats
      ? `${plan.seats_in_use} of ${plan.seats} seats taken`
      : membersText(memberCount),
  ]);
}

/** The phone's line, which has no other for the role. A day takes its room. */
export function sheetLine(
  { plan, endsSoonAt, memberCount }: Standing,
  member: OrgMemberResponse | undefined,
) {
  const { words, hasDay } = planWords(plan, endsSoonAt);
  const role = member?.is_owner
    ? "you own it"
    : member && `you're ${roleOf(member)}`;
  return joined([words, membersText(memberCount), hasDay ? null : role]);
}

function joined(parts: (string | null | undefined)[]) {
  return parts.filter(Boolean).join(" · ");
}

function planWords(plan: OrgPlanResponse | undefined, endsSoonAt: Date | null) {
  switch (plan?.state) {
    case "active": {
      const name = `${formatTierLabel(plan.tier) ?? "Team"} plan`;
      return endsSoonAt
        ? {
            words: `${name}, last day ${formatPlanWeekday(endsSoonAt)}`,
            hasDay: true,
          }
        : { words: name, hasDay: false };
    }
    case "grace":
    case "ended":
      return plan.ends_at
        ? { words: `Plan ended ${formatPlanDay(plan.ends_at)}`, hasDay: true }
        : { words: "Plan ended", hasDay: false };
    case "canceled":
      return { words: "Plan canceled", hasDay: false };
    case "none":
      return { words: "No plan yet", hasDay: false };
    default:
      return { words: null, hasDay: false };
  }
}

// The server refuses an invitation without a plan that counts
// (`assert_free_seat`, orgs/seats.py). Either answer about the plan can say so.
export function needsPlanToInvite(
  plan: OrgPlanResponse | undefined,
  status: OrgPlanStatus | null,
) {
  return (
    status?.state === "ended" ||
    (plan !== undefined && ["ended", "canceled", "none"].includes(plan.state))
  );
}

/** The line under an organization in the list. Of two with one name, it also
 *  says when each was made. */
export function rowLine(org: Org, orgs: Org[], now = new Date()) {
  const members = membersText(org.memberCount);
  const hasNamesake = orgs.some(
    (other) => other.id !== org.id && other.name.trim() === org.name.trim(),
  );
  if (!hasNamesake || !org.createdAt) return members;
  const createdAt = new Date(org.createdAt);
  const day = createdAt.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    ...(createdAt.getFullYear() === now.getFullYear()
      ? {}
      : { year: "numeric" }),
  });
  return `${members} · created ${day}`;
}

export interface Person {
  name?: string;
  handle?: string;
  avatarSrc?: string;
}
