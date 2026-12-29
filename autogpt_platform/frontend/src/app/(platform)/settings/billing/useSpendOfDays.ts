import { isSameMonth } from "date-fns";

import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";

import { sameDaysLastMonth } from "./spend-days";
import { useOrgSpend } from "./useOrgSpend";
import type { useSpendDays } from "./useSpendDays";

interface Args {
  spendDays: ReturnType<typeof useSpendDays>;
  // The part of the answer a card counts.
  countOf: (spend: OrgSpend) => number;
}

// The spend of the days picked, with what a card says beside it: this month is
// held against the same days a month ago, and a card with nothing in it tells
// days without use from an organization that never used anything.
export function useSpendOfDays({ spendDays, countOf }: Args) {
  const { choice, days, now, madeAt } = spendDays;
  const query = useOrgSpend({ from: days.from, to: days.to });
  const cents = query.data ? countOf(query.data) : null;

  const isThisMonth = choice === "this-month";
  const isFirstMonth =
    isThisMonth && madeAt !== null && isSameMonth(madeAt, now);
  const lastMonth = sameDaysLastMonth(now);
  const before = useOrgSpend({
    from: lastMonth.from,
    to: lastMonth.to,
    enabled: isThisMonth && madeAt !== null && !isFirstMonth,
  });

  const isEmpty = cents === 0;
  const ever = useOrgSpend({ enabled: isEmpty });

  return {
    spend: query.data ?? null,
    cents,
    isFirstMonth,
    before:
      isThisMonth && !isFirstMonth && before.data
        ? { cents: countOf(before.data), label: lastMonth.label }
        : null,
    isEmpty,
    isNeverUsed: isEmpty && ever.data !== undefined && countOf(ever.data) === 0,
    isLoading: query.isLoading || (isEmpty && ever.isLoading),
    isError: query.isError,
    retry: () => void query.refetch(),
  };
}
