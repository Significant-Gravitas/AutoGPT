import type { TransactionHistoryView } from "@/app/api/__generated__/models/transactionHistoryView";
import { differenceInCalendarDays } from "date-fns";

import { formatCents } from "../../../../helpers";
import {
  DELETED_TEAM,
  COMPANY_WIDE,
  NOBODY,
  withYou,
} from "../../../../org-places";
import {
  activityName,
  isRunActive,
  statusLabel,
  type Transaction,
} from "../../../AutomationCreditsTab/TransactionHistoryCard/helpers";

type View = NonNullable<TransactionHistoryView>;

const HEADINGS: Record<View, string> = {
  own: "Your charges",
  teams: "Charges in your teams",
  org: "Latest charges",
  billing: "Latest charges",
};

export function chargesHeading(
  view: TransactionHistoryView,
  onlyTeam: string | null = null,
) {
  if (onlyTeam) return `${onlyTeam}'s charges`;
  return HEADINGS[view ?? "own"];
}

const NOTHING_OF_YOURS = {
  title: "No charges yet.",
  detail: "Charges for your work in this organization will appear here.",
};
const NOTHING_IN_ORG = {
  title: "No transactions yet.",
  detail: "Credits added and charges in this organization will appear here.",
};
const EMPTY: Record<View, { title: string; detail: string }> = {
  own: NOTHING_OF_YOURS,
  teams: {
    title: "No charges yet.",
    detail: "Charges for work in your teams will appear here.",
  },
  org: NOTHING_IN_ORG,
  billing: NOTHING_IN_ORG,
};

const NOT_AMONG_THE_NEWEST = {
  title: "None of the newest charges were in your teams.",
  detail: "Older ones may be.",
};

export function noCharges(view: TransactionHistoryView, hasOlder: boolean) {
  if (hasOlder) return NOT_AMONG_THE_NEWEST;
  return EMPTY[view ?? "own"];
}

// A workflow whose name the server leaves out, without saying why.
export const UNNAMED_WORKFLOW = "Private workflow";

export function chargeName(charge: Transaction) {
  if (charge.activity_type === "block_usage") return "A step run by hand";
  if (
    charge.activity_type === "agent_run" &&
    !charge.details_hidden &&
    !charge.agent_name
  )
    return UNNAMED_WORKFLOW;
  return activityName(charge);
}

// Whose work a charge was and the team it was in. In a list of one person's
// own charges, the team alone, and in a list of one team's, the person alone.
export function chargedTo(
  charge: Transaction,
  view: TransactionHistoryView,
  isOneTeam = false,
) {
  if (charge.transaction_type === "GRANT") return "AutoGPT";
  // A step run by hand had a person behind it, so it never says that nobody
  // started it.
  const nobody = charge.activity_type === "block_usage" ? null : NOBODY;
  const person = charge.initiated_by_user_id
    ? withYou(charge.initiated_by_name, Boolean(charge.initiated_by_you))
    : nobody;
  if (charge.transaction_type !== "USAGE")
    return charge.initiated_by_user_id ? (person ?? "") : "";
  return [
    view === "own" ? null : person,
    isOneTeam
      ? null
      : charge.team_id
        ? charge.team_name || DELETED_TEAM
        : COMPANY_WIDE,
    isRunActive(charge) ? statusLabel(charge.execution_status || "") : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

export function chargeAmount(amount: number) {
  return amount > 0 ? `+${formatCents(amount)}` : formatCents(Math.abs(amount));
}

export function chargeTime(
  value: Date | string | null | undefined,
  now: Date,
): string {
  const date = value ? new Date(value) : null;
  if (!date || Number.isNaN(date.getTime())) return "Date unavailable";
  const time = date.toLocaleTimeString("en-US", {
    hour: "numeric",
    minute: "2-digit",
  });
  return `${chargeDay(date, now)}, ${time}`;
}

function chargeDay(date: Date, now: Date) {
  const daysAgo = differenceInCalendarDays(now, date);
  if (daysAgo <= 0) return "Today";
  if (daysAgo === 1) return "Yesterday";
  if (daysAgo < 7)
    return date.toLocaleDateString("en-US", { weekday: "short" });
  return date.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    ...(date.getFullYear() === now.getFullYear() ? {} : { year: "numeric" }),
  });
}
