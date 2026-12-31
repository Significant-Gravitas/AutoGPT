import type { TransactionHistoryView } from "@/app/api/__generated__/models/transactionHistoryView";
import { formatCents } from "@/lib/money";
import { environment } from "@/services/environment";
import { differenceInCalendarDays } from "date-fns";

import {
  COMPANY_WIDE,
  NOBODY,
  teamName,
  withYou,
} from "../../../../org-places";
import type { SpendDays } from "../../../../spend-days";
import {
  activityName,
  isRunActive,
  statusLabel,
  type Transaction,
} from "../../../AutomationCreditsTab/TransactionHistoryCard/helpers";

type View = NonNullable<TransactionHistoryView>;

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

export function noCharges({
  view,
  days,
  onlyThose,
  hasOlder,
}: {
  view: TransactionHistoryView;
  days: SpendDays | null;
  // What the list was narrowed to after the server sent it.
  onlyThose: "in your teams" | "yours" | null;
  hasOlder: boolean;
}) {
  if (hasOlder && onlyThose)
    return {
      title: `None of the newest charges were ${onlyThose}.`,
      detail: "Older ones may be.",
    };
  if (days) return { title: `No charges ${days.within}.`, detail: null };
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

// Whose work a charge was and the team it was in, as far as the list doesn't
// say so itself.
export function chargedTo(
  charge: Transaction,
  shows: { person: boolean; team: boolean },
) {
  if (charge.transaction_type === "GRANT") return giver(charge);
  // A step run by hand had a person behind it, so it never says that nobody
  // started it.
  const nobody = charge.activity_type === "block_usage" ? null : NOBODY;
  const person = charge.initiated_by_user_id
    ? withYou(charge.initiated_by_name, Boolean(charge.initiated_by_you))
    : nobody;
  if (charge.transaction_type !== "USAGE")
    return charge.initiated_by_user_id ? (person ?? "") : "";
  const team = charge.team_id ? teamName(charge) : COMPANY_WIDE;
  return [
    shows.person ? person : null,
    shows.team ? team : null,
    isRunActive(charge) ? statusLabel(charge.execution_status || "") : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

// On somebody's own server its administrator gives credits, not AutoGPT. Often
// they aren't in the organization, and then nobody is named.
function giver(charge: Transaction) {
  if (environment.isCloud()) return "AutoGPT";
  if (!charge.initiated_by_name) return "";
  return withYou(charge.initiated_by_name, Boolean(charge.initiated_by_you));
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
