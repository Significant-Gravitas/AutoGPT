import {
  type getV2GetPersonalOrganizationContextResponse,
  useGetV2GetPersonalOrganizationContext,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { useLastKnown } from "./useLastKnown";

// How soon a page that waits on a team plan notices that an admin changed or
// canceled it.
export const TEAM_PLAN_REFRESH_MS = 15_000;

/** Asks again while a team plan waits, or when that couldn't be read. */
export function getTeamPlanRefresh(
  response: getV2GetPersonalOrganizationContextResponse | undefined,
) {
  if (response?.status !== 200) return false;
  const isWaiting = response.data.team_plan_waiting;
  return isWaiting || isWaiting === null ? TEAM_PLAN_REFRESH_MS : false;
}

/**
 * The team plan that starts once the person creates their organization. Null
 * until that is known, so a slow answer never holds up someone buying a plan.
 * Once known, it stays while a later look can't be read.
 */
export function useWaitingTeamPlan() {
  const { data } = useGetV2GetPersonalOrganizationContext({
    query: {
      refetchInterval: ({ state }) => getTeamPlanRefresh(state.data),
      select: (res) =>
        res.status === 200
          ? {
              isWaiting: res.data.team_plan_waiting,
              organizationName: res.data.team_plan_organization_name ?? null,
            }
          : null,
    },
  });
  const plan = useLastKnown(data, data?.isWaiting !== null);
  return plan?.isWaiting ? plan : null;
}
