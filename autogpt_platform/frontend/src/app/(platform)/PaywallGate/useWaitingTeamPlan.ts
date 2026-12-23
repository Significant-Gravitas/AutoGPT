import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";

/**
 * The team plan that starts once the person creates their organization. Null
 * until that is known, so a slow answer never holds up someone buying a plan.
 */
export function useWaitingTeamPlan() {
  const { data } = useGetV2GetPersonalOrganizationContext({
    query: {
      select: (res) =>
        res.status === 200 && res.data.team_plan_waiting
          ? { organizationName: res.data.team_plan_organization_name ?? null }
          : null,
    },
  });
  return data ?? null;
}
