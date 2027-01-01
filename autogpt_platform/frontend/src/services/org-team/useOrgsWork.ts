import { useQueries } from "@tanstack/react-query";

import { getGetV2GetOrganizationPlanQueryOptions } from "@/app/api/__generated__/endpoints/orgs/orgs";

import { hasStopped, offReason, type StoppedPlan } from "./plan-status";
import { useOrgTeamStore } from "./store";
import { orgPlanRequest } from "./useOrgPlan";

export interface StoppedOrg {
  organizationID: string;
  plan: StoppedPlan;
  orgName: string;
  offReason: string;
}

// As useOrgWork, for a list whose items may be of several organizations: those
// among them where no work can start.
export function useOrgsWork(organizationIDs: string[]): StoppedOrg[] {
  const orgs = useOrgTeamStore((state) => state.orgs);
  const organizations = organizationIDs.map((id) =>
    orgs.find((org) => org.id === id),
  );
  const plans = useQueries({
    queries: organizationIDs.map((id, i) =>
      getGetV2GetOrganizationPlanQueryOptions(
        id,
        orgPlanRequest(id, organizations[i]),
      ),
    ),
  });
  return organizationIDs.flatMap((organizationID, i) => {
    const plan = plans[i].data;
    const orgName = organizations[i]?.name;
    if (!plan || !orgName || !hasStopped(plan)) return [];
    return [
      { organizationID, plan, orgName, offReason: offReason(plan, orgName) },
    ];
  });
}
