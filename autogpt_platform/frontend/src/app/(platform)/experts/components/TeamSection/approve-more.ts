import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import { describeResetTime } from "@/app/(platform)/experts/helpers";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { formatMoney } from "@/lib/credits";

interface Args {
  name: string;
  /** Null when it isn't known. */
  teamName: string | null;
  budgets: NonNullable<TeamExpert["budgets"]>;
  used: TeamExpertLimitsUsed | null;
  now: Date;
}

/** What somebody agrees to who lets a team's expert spend past its threshold. */
export function askToApprove({ name, teamName, budgets, used, now }: Args) {
  const isByDay = budgets.approval_window === "day";
  const spent = (isByDay ? used?.daily : used?.weekly)?.used ?? null;
  const { approval_threshold: threshold } = budgets;
  const limits = [
    budgets.weekly !== null && `${formatMoney(budgets.weekly)} a week`,
    budgets.daily !== null && `${formatMoney(budgets.daily)} a day`,
    budgets.five_hour !== null &&
      `${formatMoney(budgets.five_hour)} in 5 hours`,
  ].filter((limit) => limit !== false);
  return [
    spent !== null &&
      `${name} has used ${formatMoney(spent)} ${isByDay ? "today" : "this week"}.`,
    `Approving lets ${name} go past ${threshold === null ? "its threshold" : formatMoney(threshold)} for everyone in ${nameInSentence(teamName ?? "the team")} until ${isByDay ? sayEndOfDay(used, now) : "the week ends"}.`,
    limits.length > 0 && `The limits still hold: ${limits.join(", ")}.`,
  ]
    .filter(Boolean)
    .join(" ");
}

/** The server's day, on the reader's clock: "6:00 PM", "tomorrow at 1:00 AM". */
function sayEndOfDay(used: TeamExpertLimitsUsed | null, now: Date) {
  const when = used && describeResetTime(used.daily.from_zero_at, now);
  return when ? when.replace(/^at /, "") : "midnight UTC";
}
