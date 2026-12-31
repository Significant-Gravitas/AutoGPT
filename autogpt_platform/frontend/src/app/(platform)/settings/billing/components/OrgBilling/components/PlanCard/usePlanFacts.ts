import { startOfMonth } from "date-fns";

import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { useNowMinute } from "@/hooks/useNowMinute";
import { useOrgPeople } from "@/services/org-team/useOrgPeople";

import { useCreditsPace } from "@/services/org-team/useCreditsPace";
import { useOrgSpend } from "@/services/org-team/useOrgSpend";
import { useAutomationCreditsBalance } from "@/services/org-team/useAutomationCreditsBalance";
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
  // The server says who may not see it, so no role is asked about here.
  const balance = useAutomationCreditsBalance();
  const canSeeBalance = !balance.isForbidden;
  const pace = useCreditsPace({ enabled: balance.balanceCents !== null });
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
      isLoading: balance.isLoading,
      onRetry: balance.isError ? () => void balance.refetch() : undefined,
    },
    usedThisMonth: {
      value: formatCents(month.data?.total_spent ?? 0),
      line: month.data ? mostUsedLine(month.data) : null,
      isLoading: month.isLoading,
      onRetry: month.isError ? () => void month.refetch() : undefined,
    },
  };
}
