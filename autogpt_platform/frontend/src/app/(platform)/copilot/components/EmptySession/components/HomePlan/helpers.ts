import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { nameOnRecord } from "@/components/contextual/PlanContact/message";
import {
  formatComingPlanDay,
  formatPlanDay,
} from "@/services/org-team/plan-status";
import { Key, storage } from "@/services/storage/local-storage";

/** Why Home's message box is off: the plan has ended or was canceled, or there
 *  never was one. */
export type PlanNoticeKind = "ended" | "none" | "canceled";

export interface PlanNotice {
  kind: PlanNoticeKind;
  organizationId: string;
  orgName: string;
  /** The owner's name, or their address when they have none, which is never
   *  shown. */
  ownerName: string | null;
  canRenew: boolean;
  endsAt: Date | string | null;
}

const DAY_MS = 24 * 60 * 60_000;
// From here on the strip stays until the plan ends.
const LAST_DAYS = 3;

function asSubject(ownerName: string | null) {
  const owner = nameOnRecord(ownerName);
  return owner ? `${owner}, its owner,` : "Its owner";
}

const STILL_OFF: Record<PlanNoticeKind, string> = {
  ended: "Not renewed yet.",
  none: "No plan yet.",
  canceled: "No new plan yet.",
};

export function getCardCopy(notice: PlanNotice) {
  return {
    title: getTitle(notice),
    description: getDescription(notice),
    stillOff: `Checked just now. ${STILL_OFF[notice.kind]}`,
    boxHint:
      notice.kind === "ended"
        ? "New chats start again when the plan is renewed"
        : `Chats start here when ${notice.orgName} has a plan`,
  };
}

function getTitle({ kind, orgName: org, endsAt }: PlanNotice) {
  if (kind === "none") return `${org} has no plan yet`;
  if (kind === "canceled") return `${org}'s plan was canceled`;
  return `${org}'s plan ended${endsAt ? ` on ${formatPlanDay(endsAt)}` : ""}`;
}

function getDescription({
  kind,
  orgName: org,
  ownerName,
  canRenew,
}: PlanNotice) {
  const owner = asSubject(ownerName);
  if (kind === "ended") {
    return canRenew
      ? `${org} is read-only for now. Everyone's chats, workflows and results are saved. AutoGPT renews plans by email, and ${org} switches back on by itself.`
      : `${org} is read-only for now. Your chats, workflows and results are saved. ${owner} can renew the plan.`;
  }
  if (!canRenew) {
    const start = kind === "canceled" ? "start again" : "start";
    return `Chats and workflows ${start} when ${org} has a plan. Your chats, workflows and results are saved. ${owner} can ask AutoGPT for one.`;
  }
  return kind === "canceled"
    ? "Chats and workflows start again with a new plan. Everyone's chats, workflows and results are saved. AutoGPT sets plans up by email."
    : `Chats and workflows start when it has one. AutoGPT sets plans up by email, and ${org} switches on by itself.`;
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

function getEndingMessage(status: OrgPlanStatus, now: number) {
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
    : `Nothing you make will be deleted. ${asSubject(status.owner_name)} looks after the plan.`;
  return `${org}'s plan ends ${when}. ${getAftermath(status, daysLeft, now)} ${kept}`;
}

/** In the grace days, when it has ended and everything still works. */
function getGraceMessage(status: OrgPlanStatus, now: number) {
  const { org_name: org, ends_at, full_access_until, can_renew } = status;
  if (!ends_at || !full_access_until) return null;
  const today = new Date(now);
  const next = can_renew
    ? "After that it's read-only until renewed."
    : `${asSubject(status.owner_name)} can renew it.`;
  return `${org}'s plan ended on ${formatPlanDay(ends_at, today)}. Everything works until ${formatComingPlanDay(full_access_until, today)}. ${next}`;
}

export function getStripMessage(status: OrgPlanStatus, now: number) {
  if (status.state === "ending") return getEndingMessage(status, now);
  return status.state === "grace" ? getGraceMessage(status, now) : null;
}

/** Those who can't renew it aren't reminded of an end, but are of the grace
 *  days: they can still ask for more time. */
export function canCloseStrip(status: OrgPlanStatus, now: number) {
  const isGrace = status.state === "grace";
  if (isGrace && !status.can_renew) return false;
  const until = isGrace ? status.full_access_until : status.ends_at;
  return !!until && daysUntilLastDay(until, now) > LAST_DAYS;
}

interface ClosedStrip {
  endsAt: string;
  day: string;
}

/** What closing the strip now is remembered as: for this end date, so that a
 *  later one is told of again, and on this day of the person's own. */
export function closedNow({ ends_at }: OrgPlanStatus, now: number) {
  return {
    endsAt: ends_at ? new Date(ends_at).toISOString() : "",
    day: new Date(now).toDateString(),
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
