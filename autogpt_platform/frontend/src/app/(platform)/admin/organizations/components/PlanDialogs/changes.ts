import type { OrgPlanInput } from "@/app/api/__generated__/models/orgPlanInput";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import type { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import { getPlanName, pluralize } from "../../../users/helpers";
import { addYear, formatLastDay } from "../../dates";
import { isCanceled, isLargerTier } from "../../plan";
import { fitsButton } from "../CustomerSetups/names";
import type { ChangeKind } from "../NowAfter";

/** What a plan is after a change: its terms, active. */
export interface NextPlan {
  tier: SubscriptionTier;
  seats: number;
  endsAt: Date | null;
}

export interface PlanChange {
  field: "status" | "tier" | "seats" | "last-day";
  kind: ChangeKind;
  /** The change in a sentence that lists them. */
  text: string;
  /** The buttons, when it is the only one. */
  keep: string;
  action: string;
}

export function getChanges(
  name: string,
  plan: OrgPlanView,
  next: NextPlan,
): PlanChange[] {
  const it = fitsButton(name) ? ` ${name}` : "";
  const changes: PlanChange[] = [];
  if (isCanceled(plan)) {
    changes.push({
      field: "status",
      kind: "more",
      text: "the plan starts again",
      keep: "Keep it canceled",
      action: "Start the plan again",
    });
  }
  if (next.tier !== plan.tier) {
    const before = getPlanName(plan.tier);
    const after = getPlanName(next.tier);
    changes.push({
      field: "tier",
      kind: isLargerTier(next.tier, plan.tier) ? "more" : "less",
      text: `${after} instead of ${before}`,
      keep: `Keep ${before}`,
      action: `Move${it} to ${after}`,
    });
  }
  if (next.seats !== plan.seats) {
    const more = next.seats > plan.seats;
    const difference = Math.abs(next.seats - plan.seats);
    changes.push({
      field: "seats",
      kind: more ? "more" : "less",
      text: `${difference.toLocaleString("en-US")} ${more ? "more" : "fewer"} ${difference === 1 ? "seat" : "seats"}`,
      keep: `Keep ${pluralize(plan.seats, "seat")}`,
      action: `Change${it} to ${pluralize(next.seats, "seat")}`,
    });
  }
  const lastDay = getLastDayChange(it, plan.ends_at, next.endsAt);
  if (lastDay) changes.push(lastDay);
  return changes;
}

function getLastDayChange(
  it: string,
  before: Date | null,
  after: Date | null,
): PlanChange | null {
  if (before?.getTime() === after?.getTime()) return null;
  const keep = before ? `Keep ${formatLastDay(before)}` : "Keep no last day";
  const shared = { field: "last-day", keep } as const;
  if (!after) {
    return {
      ...shared,
      kind: "more",
      text: "no last day any more",
      action: it ? `Give${it} no last day` : "Take the last day off",
    };
  }
  const day = formatLastDay(after);
  if (before && after > before) {
    const isAYearOn = addYear(before).getTime() === after.getTime();
    return {
      ...shared,
      kind: "more",
      text: isAYearOn
        ? "the last day moves a year on"
        : `the last day moves to ${day}`,
      action: `Extend${it} to ${day}`,
    };
  }
  return {
    ...shared,
    kind: "less",
    text: before
      ? `the last day moves back to ${day}`
      : `${day} is its last day`,
    action: `End${it} on ${day}`,
  };
}

const COUNTS = ["One change", "Two changes", "Three changes", "Four changes"];
const FIELDS = { tier: "tier", seats: "seats", "last-day": "last day" };

/** "Two changes: Enterprise instead of Business, and 5 more seats. The last
 * day stays as it is." */
export function describeChanges(changes: PlanChange[]) {
  if (changes.length === 0) return null;
  const texts = changes.map((change) => change.text);
  const list =
    texts.length === 1
      ? texts[0]
      : `${texts.slice(0, -1).join(", ")}, and ${texts.at(-1)}`;
  const kept = (["tier", "seats", "last-day"] as const)
    .filter((field) => !changes.some((change) => change.field === field))
    .map((field) => FIELDS[field]);
  return [
    `${COUNTS[changes.length - 1]}: ${list}.`,
    kept.length > 0 ? describeKept(kept) : null,
  ]
    .filter(Boolean)
    .join(" ");
}

function describeKept(kept: string[]) {
  const list =
    kept.length === 1
      ? kept[0]
      : `${kept.slice(0, -1).join(", ")} and ${kept.at(-1)}`;
  const isLastDayFirst = kept[0] === FIELDS["last-day"];
  const start = isLastDayFirst ? `The ${list}` : capitalize(list);
  const isOne = kept.length === 1 && kept[0] !== FIELDS.seats;
  return `${start} ${isOne ? "stays as it is" : "stay as they are"}.`;
}

function capitalize(text: string) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function toChangedPlan(next: NextPlan): Partial<OrgPlanInput> {
  return { tier: next.tier, seats: next.seats, ends_at: next.endsAt };
}
