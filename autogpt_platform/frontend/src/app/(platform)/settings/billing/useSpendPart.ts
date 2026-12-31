import { startOfMonth } from "date-fns";
import { useState } from "react";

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

  // Known once, it stays known, also when a month that failed answers after all
  // and only then asks for all the days: the cards mustn't give way to waiting.
  const [wasKnown, setWasKnown] = useState(false);
  const isKnown =
    month.isFetched && (!seesTeams || ever.isFetched || ever.failureCount > 0);
  if (isKnown && !wasKnown) setWasKnown(true);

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
    retryMonth: () => void month.refetch(),
    seesTeams,
    // Every team that ever used something, which the month can't say.
    ever: ever.data,
    isScopeKnown: isKnown || wasKnown,
    state: state(),
    retry: () => void ever.refetch(),
  } as const;
}

function hasRows(spend: OrgSpend | undefined) {
  return spend !== undefined && spend.teams.length > 0;
}
