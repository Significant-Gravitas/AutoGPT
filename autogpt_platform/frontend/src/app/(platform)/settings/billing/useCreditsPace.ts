import { differenceInCalendarDays, startOfDay, subDays } from "date-fns";

import { useNowMinute } from "@/hooks/useNowMinute";

import { useOrgDetails } from "./useOrgDetails";
import { useOrgSpend } from "./useOrgSpend";

const PACE_DAYS = 30;

export interface CreditsPace {
  // Null until it is known.
  centsPerDay: number | null;
  ageInDays: number;
}

// What the organization uses a day: the last 30 days, or its whole life if it
// is younger.
export function useCreditsPace({ enabled }: { enabled: boolean }): CreditsPace {
  const now = useNowMinute();
  // The same instant all day, so the spend is asked for once.
  const from = startOfDay(subDays(now, PACE_DAYS - 1));
  const spend = useOrgSpend({ from, enabled });
  const { madeAt } = useOrgDetails({ enabled });

  const isKnown = spend.data !== undefined && madeAt !== null;
  const ageInDays = madeAt ? differenceInCalendarDays(now, madeAt) : 0;
  // The day it was made and today both count. Never none, on a computer whose
  // clock is behind the server's.
  const days = Math.min(PACE_DAYS, Math.max(1, ageInDays + 1));

  return {
    centsPerDay: isKnown ? (spend.data?.total_spent ?? 0) / days : null,
    ageInDays,
  };
}
