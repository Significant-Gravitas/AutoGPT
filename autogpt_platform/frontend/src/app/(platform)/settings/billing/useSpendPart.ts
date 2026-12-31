import { startOfMonth } from "date-fns";

import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import { useNowMinute } from "@/hooks/useNowMinute";

import { useOrgSpend } from "@/services/org-team/useOrgSpend";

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
  const seesTeams = month.data?.view === "teams";
  const ever = useOrgSpend({
    enabled: seesTeams || (hasNoPlan && !hasRows(month.data)),
  });

  // The two are read apart, so the month can hold a team's first use before the
  // spend of all days does.
  const everOrMonth = hasRows(ever.data) ? ever.data : month.data;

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
    isMonthError: month.isError,
    retryMonth: () => void month.refetch(),
    seesTeams,
    // Every team that ever used something, which the month alone can't say.
    ever: ever.data && everOrMonth,
    isScopeKnown:
      month.isFetched &&
      (!seesTeams || ever.isFetched || ever.failureCount > 0),
    state: state(),
    retry: () => void ever.refetch(),
  } as const;
}

function hasRows(spend: OrgSpend | undefined) {
  return spend !== undefined && spend.teams.length > 0;
}
