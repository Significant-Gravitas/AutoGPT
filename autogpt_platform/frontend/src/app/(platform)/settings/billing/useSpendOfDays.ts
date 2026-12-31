import { isSameMonth } from "date-fns";
import { useState } from "react";

import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";

import { sumOf } from "./components/OrgBilling/components/SpendCard/spend-scope";
import { sameDaysLastMonth } from "./spend-days";
import { useOrgSpend } from "@/services/org-team/useOrgSpend";
import type { useSpendDays } from "./useSpendDays";

interface Args {
  spendDays: ReturnType<typeof useSpendDays>;
  // The part of the answer a card counts.
  rowsOf: (spend: OrgSpend) => { total_spent: number }[];
}

// The spend of the days picked, with what a card says beside it: this month is
// held against the same days a month ago, and a card with nothing in it tells
// days without use from an organization that never used anything. A refund can
// bring a sum to nothing, so no use means no rows.
export function useSpendOfDays({ spendDays, rowsOf }: Args) {
  const { choice, days, now, madeAt } = spendDays;
  const query = useOrgSpend({ from: days.from, to: days.to });
  const rows = query.data ? rowsOf(query.data) : null;

  const isThisMonth = choice === "this-month";
  const isFirstMonth =
    isThisMonth && madeAt !== null && isSameMonth(madeAt, now);
  const lastMonth = sameDaysLastMonth(now);
  const before = useOrgSpend({
    from: lastMonth.from,
    to: lastMonth.to,
    enabled: isThisMonth && madeAt !== null && !isFirstMonth,
  });

  const isEmpty = rows?.length === 0;
  const ever = useOrgSpend({ enabled: isEmpty });
  const isLoading = query.isLoading || (isEmpty && ever.isLoading);

  // Whose charges to ask for, and of which days, follows from the first answer.
  // Once there was one, or it failed, the charges stay while others are read.
  const [isReady, setIsReady] = useState(false);
  const hasFailed = query.failureCount > 0 || ever.failureCount > 0;
  if (!isReady && (!isLoading || hasFailed)) setIsReady(true);

  return {
    spend: query.data ?? null,
    // Of all days, asked for only where the days picked hold nothing.
    everSpend: ever.data ?? null,
    cents: rows ? sumOf(rows) : null,
    isFirstMonth,
    before:
      isThisMonth && !isFirstMonth && before.data
        ? { cents: sumOf(rowsOf(before.data)), label: lastMonth.label }
        : null,
    isEmpty,
    isNeverUsed:
      isEmpty && ever.data !== undefined && rowsOf(ever.data).length === 0,
    isLoading,
    isReady,
    isError: query.isError,
    retry: () => void query.refetch(),
  };
}
