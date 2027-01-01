import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import {
  type ApprovalItem,
  isBare,
  isGateReview,
  isHeldRead,
} from "@/app/(platform)/copilot/components/ApprovalQueue/helpers";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import type { StoppedOrg } from "@/services/org-team/useOrgsWork";
import type { AttentionListRow } from "./useHeldReview";

// A passage this short is shown whole on the row, so it can be released from there.
export const PASSAGE_FITS = 180;

// A held AutoPilot call the gate wrote a headline for; older rows keep the generic row.
export function isHeldCall(item: HomeAttentionItem) {
  return (
    item.kind === "approval" &&
    !!item.review &&
    isGateReview(item.review) &&
    !!item.headline
  );
}

// The row shows everything the card would, so it may be approved without opening it.
export function isInformed(item: ApprovalItem) {
  if (item.spend || item.subject.irreversible) return false;
  if (isHeldRead(item))
    return item.unjudged || (item.passage ?? "").length <= PASSAGE_FITS;
  return isBare(item);
}

export function receiptText(item: ApprovalItem, approved: boolean) {
  if (isHeldRead(item))
    return approved
      ? `Released · ${item.reader} is reading it`
      : `Kept out · ${item.reader} was told`;
  return approved
    ? `Approved · ${AUTOPILOT_NAME} is on it`
    : `Rejected · ${AUTOPILOT_NAME} was told`;
}

// "3h", "40m": narrow enough for a column of twenty rows.
export function shortAge(createdAt: Date | string, now = new Date()) {
  const minutes = Math.max(
    1,
    Math.floor((now.getTime() - new Date(createdAt).getTime()) / 60_000),
  );
  const [value, unit] =
    minutes < 60
      ? [minutes, "minute"]
      : minutes < 24 * 60
        ? [Math.floor(minutes / 60), "hour"]
        : [Math.floor(minutes / (24 * 60)), "day"];
  return new Intl.NumberFormat(undefined, {
    style: "unit",
    unit,
    unitDisplay: "narrow",
  }).format(value);
}

export function headlineButtonId(itemID: string) {
  return `held-${itemID.replace(/[^a-zA-Z0-9_-]/g, "-")}`;
}

// "4 released · 1 kept out · 1 answered elsewhere"
export function reviewTally(rows: AttentionListRow[]) {
  const counts = new Map<string, number>();
  for (const { receipt } of rows) {
    if (!receipt) continue;
    const label = receipt.text.split(" · ")[0].toLowerCase();
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  return [...counts].map(([label, n]) => `${n} ${label}`).join(" · ");
}

// The organization whose plan an item's answer needs, null for one that needs
// none. A question is answered in its chat, and is always of the organization
// that is open: the list holds no other's.
export function planOwnerOf(
  { kind, review, team_expert }: HomeAttentionItem,
  openOrgID: string | null,
) {
  if (team_expert) return team_expert.organization_id;
  if (kind === "question") return openOrgID;
  return kind === "approval" ? (review?.organization_id ?? null) : null;
}

// What can be answered first, then what waits for a plan, by organization, each
// in the order it came. An answer already given waits for nothing.
export function splitByPlan(
  rows: AttentionListRow[],
  stoppedOrgs: StoppedOrg[],
  openOrgID: string | null,
) {
  function waitsFor({ item, receipt }: AttentionListRow) {
    const owner = receipt ? null : planOwnerOf(item, openOrgID);
    return stoppedOrgs.find((org) => org.organizationID === owner);
  }
  return {
    working: rows.filter((row) => !waitsFor(row)),
    waiting: stoppedOrgs
      .map((org) => ({
        ...org,
        rows: rows.filter((row) => waitsFor(row) === org),
      }))
      .filter((org) => org.rows.length > 0),
  };
}
