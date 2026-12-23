import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";

// How soon a page that waits on a team plan notices that an admin changed or
// canceled it.
export const TEAM_PLAN_REFRESH_MS = 15_000;

/**
 * The team plan that starts once the person creates their organization. Null
 * until that is known, so a slow answer never holds up someone buying a plan.
 */
export function useWaitingTeamPlan() {
  const { data } = useGetV2GetPersonalOrganizationContext({
    query: {
      refetchInterval: ({ state }) =>
        state.data?.status === 200 && state.data.data.team_plan_waiting
          ? TEAM_PLAN_REFRESH_MS
          : false,
      select: (res) =>
        res.status === 200 && res.data.team_plan_waiting
          ? { organizationName: res.data.team_plan_organization_name ?? null }
          : null,
    },
  });
  return data ?? null;
}
