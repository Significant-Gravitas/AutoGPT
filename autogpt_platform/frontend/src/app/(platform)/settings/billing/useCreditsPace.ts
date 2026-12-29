import { differenceInCalendarDays, startOfDay, subDays } from "date-fns";
import { useState } from "react";

import { useGetV2GetOrganizationDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";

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
  const organizationID = useOrgTeamStore((state) => state.activeOrgID);
  const [from] = useState(() => startOfDay(subDays(new Date(), PACE_DAYS - 1)));
  const spend = useOrgSpend({ from, enabled });
  const organization = useGetV2GetOrganizationDetails(organizationID ?? "", {
    request: getTenantRequestInit(organizationID, null),
    query: {
      enabled: enabled && Boolean(organizationID),
      select: (response) =>
        response.status === 200 ? response.data : undefined,
    },
  });

  const isKnown = spend.data !== undefined && organization.data !== undefined;
  const ageInDays = organization.data
    ? differenceInCalendarDays(
        new Date(),
        new Date(organization.data.created_at),
      )
    : 0;
  const days = Math.min(PACE_DAYS, Math.max(1, ageInDays));

  return {
    centsPerDay: isKnown ? (spend.data?.total_spent ?? 0) / days : null,
    ageInDays,
  };
}
