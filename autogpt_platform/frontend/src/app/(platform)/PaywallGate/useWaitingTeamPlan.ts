import {
  type getV2GetPersonalOrganizationContextResponse,
  useGetV2GetPersonalOrganizationContext,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { useIsAnsweringInvitation } from "@/components/contextual/InvitationSheet/useIsAnsweringInvitation";
import { toWaitingPlan } from "@/components/contextual/StartOrganization/helpers";
import { useLastKnown } from "@/hooks/useLastKnown";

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
 *
 * With `watch`, it is read again and again while `enabled`, also when none
 * waited at first: an admin may set one up any time. Null while not `enabled`.
 * That page has an invitation's sheet over it, and waits while it is open.
 */
export function useWaitingTeamPlan(watch?: { enabled: boolean }) {
  const isHeld = useIsAnsweringInvitation() && watch !== undefined;
  const { data } = useGetV2GetPersonalOrganizationContext({
    query: {
      ...(watch && { enabled: watch.enabled, staleTime: 0 }),
      refetchInterval: ({ state }) => {
        if (isHeld) return false;
        return watch ? TEAM_PLAN_REFRESH_MS : getTeamPlanRefresh(state.data);
      },
      refetchOnWindowFocus: !isHeld,
      refetchOnReconnect: !isHeld,
      select: (res) =>
        res.status === 200
          ? {
              isWaiting: res.data.team_plan_waiting,
              plan: toWaitingPlan(res.data),
            }
          : null,
    },
  });
  const known = useLastKnown(data, data?.isWaiting !== null && !isHeld);
  if (watch && !watch.enabled) return null;
  return known?.isWaiting ? known.plan : null;
}
