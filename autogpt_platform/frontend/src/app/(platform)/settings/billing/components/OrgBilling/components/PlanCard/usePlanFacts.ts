import { startOfMonth } from "date-fns";

import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { useNowMinute } from "@/hooks/useNowMinute";

import { useCreditsPace } from "../../../../useCreditsPace";
import { useOrgPeople } from "@/services/org-team/useOrgPeople";
import { useOrgSpend } from "../../../../useOrgSpend";
import { useAutomationCreditsBalance } from "../../../AutomationCreditsTab/useAutomationCreditsBalance";
import { formatCents } from "../../../../helpers";
import { balanceLine, mostUsedLine, whoSeesBalance } from "./money-words";
import { lastDayFact } from "./plan-words";
import { describeSeats } from "./seat-words";

// The card's numbers, each read by itself: a slow one never holds back the
// plan.
export function usePlanFacts(plan: OrgPlanResponse) {
  const now = new Date(useNowMinute());
  const people = useOrgPeople();
  const { members } = people;
  const balance = useAutomationCreditsBalance({
    enabled: people.canSeeBalance,
  });
  const canSeeBalance = people.canSeeBalance && !balance.isForbidden;
  const pace = useCreditsPace({ enabled: canSeeBalance });
  const month = useOrgSpend({
    from: startOfMonth(now),
    enabled: canSeeBalance,
  });

  const seats = describeSeats(plan, members.length);
  const showsLastDay = plan.state !== "canceled" && plan.state !== "none";

  return {
    now,
    memberCount: members.length,
    seats: {
      ...seats,
      isLoading: people.isLoading,
      onRetry: people.isError ? () => void people.refetch() : undefined,
    },
    lastDay: !showsLastDay
      ? null
      : plan.ends_at
        ? lastDayFact(plan.ends_at, now)
        : { value: "No end date", line: null },
    canSeeBalance,
    balanceShownTo: people.isLoading ? null : whoSeesBalance(members),
    credits: {
      value: formatCents(balance.balanceCents ?? 0),
      line: balanceLine({
        balanceCents: balance.balanceCents ?? 0,
        pace,
        plan,
        now,
      }),
      isLoading: people.isLoading || balance.isLoading,
      onRetry: balance.isError ? () => void balance.refetch() : undefined,
    },
    usedThisMonth: {
      value: formatCents(month.data?.total_spent ?? 0),
      line: month.data ? mostUsedLine(month.data) : null,
      isLoading: people.isLoading || month.isLoading,
      onRetry: month.isError ? () => void month.refetch() : undefined,
    },
  };
}
