import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import {
  formatComingPlanDay,
  formatPlanDay,
} from "@/services/org-team/plan-status";
import { Key, storage } from "@/services/storage/local-storage";

/** Why Home's message box is off: the plan has ended, or there never was one. */
export type PlanNoticeKind = "ended" | "missing";

/** Billing, with its email about the plan open. */
export const PLAN_EMAIL_PATH = "/settings/billing?email=time";

const DAY_MS = 24 * 60 * 60_000;
// From here on the strip stays until the plan ends.
const LAST_DAYS = 3;

function ownerFirstName({ owner_name }: OrgPlanStatus) {
  return owner_name?.trim().split(/\s+/)[0] || null;
}

function asSubject(status: OrgPlanStatus) {
  const owner = ownerFirstName(status);
  return owner ? `${owner}, its owner,` : "Its owner";
}

export function getCardCopy(kind: PlanNoticeKind, status: OrgPlanStatus) {
  const { org_name: org, ends_at, can_renew } = status;
  if (kind === "missing") {
    return {
      title: `${org} has no plan yet`,
      description: `Chats and workflows start when it has one. AutoGPT sets plans up by email, and ${org} switches on by itself.`,
      action: "Email AutoGPT to set one up",
      stillOff: "Checked just now. No plan yet.",
      boxHint: `Chats start here when ${org} has a plan`,
    };
  }
  return {
    title: `${org}'s plan ended${ends_at ? ` on ${formatPlanDay(ends_at)}` : ""}`,
    description: can_renew
      ? `${org} is read-only for now. Everyone's chats, workflows and results are saved. AutoGPT renews plans by email, and ${org} switches back on by itself.`
      : `${org} is read-only for now. Your chats, workflows and results are saved. ${asSubject(status)} can renew the plan.`,
    action: can_renew
      ? "Email AutoGPT to renew"
      : `Ask ${ownerFirstName(status) ?? "its owner"} to renew`,
    stillOff: "Checked just now. Not renewed yet.",
    boxHint: "New chats start again when the plan is renewed",
  };
}

export function getReturnCopy(kind: PlanNoticeKind, organizationName: string) {
  return kind === "missing"
    ? {
        title: `${organizationName} has a plan`,
        description: "Chats and workflows are on.",
      }
    : {
        title: `${organizationName}'s plan was renewed`,
        description: "Everything works again.",
      };
}

/** Days until the plan's last day, which is the UTC day before `endsAt`: 0 on
 *  the last day itself. */
export function daysUntilLastDay(endsAt: Date | string, now: number) {
  const lastDay = Math.floor((new Date(endsAt).getTime() - 1) / DAY_MS);
  return lastDay - Math.floor(now / DAY_MS);
}

// What follows the last day: everything goes on through the grace days, where
// the installation has some.
function getAftermath(
  { ends_at, full_access_until }: OrgPlanStatus,
  daysLeft: number,
  now: number,
) {
  const hasGraceDays =
    !!ends_at &&
    !!full_access_until &&
    new Date(full_access_until).getTime() > new Date(ends_at).getTime();
  if (hasGraceDays) {
    return `Everything works until ${formatComingPlanDay(full_access_until, new Date(now))}. After that it's read-only until renewed.`;
  }
  return `${daysLeft <= 0 ? "From tomorrow" : "After that"} it's read-only until renewed.`;
}

export function getEndingMessage(status: OrgPlanStatus, now: number) {
  const { org_name: org, ends_at, can_renew } = status;
  if (!ends_at) return null;
  const daysLeft = daysUntilLastDay(ends_at, now);
  const day = formatComingPlanDay(ends_at, new Date(now));
  // Only those who can do something about it are told how long they have.
  const inDays = can_renew ? `, in ${daysLeft} days` : "";
  const when =
    daysLeft <= 0
      ? "today"
      : daysLeft === 1
        ? `tomorrow, ${day}`
        : `on ${day}${inDays}`;
  const kept = can_renew
    ? "Nothing is deleted."
    : `Nothing you make will be deleted. ${asSubject(status)} looks after the plan.`;
  return `${org}'s plan ends ${when}. ${getAftermath(status, daysLeft, now)} ${kept}`;
}

export function canCloseStrip({ ends_at }: OrgPlanStatus, now: number) {
  return !!ends_at && daysUntilLastDay(ends_at, now) > LAST_DAYS;
}

interface ClosedStrip {
  endsAt: string;
  day: string;
}

/** What closing the strip now is remembered as: for this end date, so that a
 *  later one is told of again, and on this UTC day, as the days left count. */
export function closedNow({ ends_at }: OrgPlanStatus, now: number) {
  return {
    endsAt: ends_at ? new Date(ends_at).toISOString() : "",
    day: new Date(now).toISOString().slice(0, 10),
  };
}

/** Somebody who can renew the plan is reminded the next day; everybody else
 *  has read it. */
export function isStripClosed(
  status: OrgPlanStatus,
  closed: ClosedStrip | null,
  now: number,
) {
  const current = closedNow(status, now);
  return (
    closed?.endsAt === current.endsAt &&
    (!status.can_renew || closed.day === current.day)
  );
}

function readClosedStrips(): Record<string, ClosedStrip> {
  try {
    const parsed = JSON.parse(storage.get(Key.HOME_PLAN_STRIP_CLOSED) ?? "{}");
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

export function readClosedStrip(organizationId: string) {
  return readClosedStrips()[organizationId] ?? null;
}

export function rememberClosedStrip(
  organizationId: string,
  closed: ClosedStrip,
) {
  storage.set(
    Key.HOME_PLAN_STRIP_CLOSED,
    JSON.stringify({ ...readClosedStrips(), [organizationId]: closed }),
  );
}
