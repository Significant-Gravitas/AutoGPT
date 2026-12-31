import { startOfMonth } from "date-fns";

import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import { useNowMinute } from "@/hooks/useNowMinute";

import { useOrgSpend } from "./useOrgSpend";

interface Args {
  plan: OrgPlanResponse | undefined;
  isPlanLoading: boolean;
}

// Whether Billing has a part about spend. Without a plan there is one only if
// something was ever spent; with any other plan, over or not, there always is.
// Until that is known it is loading, so that no card shows and goes away again.
export function useSpendPart({ plan, isPlanLoading }: Args) {
  const month = useOrgSpend({ from: startOfMonth(useNowMinute()) });
  const hasNoPlan = plan?.state === "none";
  const ever = useOrgSpend({ enabled: hasNoPlan && !hasRows(month.data) });

  function state() {
    if (hasRows(month.data) || hasRows(ever.data)) return "shown";
    if (isPlanLoading) return "loading";
    if (!hasNoPlan) return "shown";
    if (ever.data) return "none";
    return ever.isError ? "failed" : "loading";
  }

  return {
    // As much of the month's spend as the server gives this reader.
    month: month.data,
    // Answered once, if only with an error: a card that then asks again must not
    // send the page back to its loading state, which would take the card away.
    isMonthKnown: month.isFetched,
    state: state(),
    retry: () => void ever.refetch(),
  } as const;
}

function hasRows(spend: OrgSpend | undefined) {
  return spend !== undefined && spend.teams.length > 0;
}
