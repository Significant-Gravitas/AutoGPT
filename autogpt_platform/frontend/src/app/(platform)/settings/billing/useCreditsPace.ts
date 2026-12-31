import { differenceInCalendarDays, startOfDay, subDays } from "date-fns";

import { useGetV2GetOrganizationDetails } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useNowMinute } from "@/hooks/useNowMinute";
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
  const now = useNowMinute();
  // The same instant all day, so the spend is asked for once.
  const from = startOfDay(subDays(now, PACE_DAYS - 1));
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
    ? differenceInCalendarDays(now, new Date(organization.data.created_at))
    : 0;
  // The day it was made and today both count. Never none, on a computer whose
  // clock is behind the server's.
  const days = Math.min(PACE_DAYS, Math.max(1, ageInDays + 1));

  return {
    centsPerDay: isKnown ? (spend.data?.total_spent ?? 0) / days : null,
    ageInDays,
  };
}
