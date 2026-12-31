import {
  type getV2GetPersonalOrganizationContextResponse,
  useGetV2GetPersonalOrganizationContext,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { WaitingPlanTerms } from "@/app/api/__generated__/models/waitingPlanTerms";
import { okData } from "@/app/api/helpers";
import { useLastKnown } from "@/app/(platform)/PaywallGate/useLastKnown";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";

export interface WaitingPlan {
  name: string | null;
  about: string | null;
  terms: WaitingPlanTerms | null;
}

/**
 * The team plan AutoGPT set up for the person, which starts with their
 * organization. An answer that never came, or the server's "couldn't be read",
 * isn't a no: the plan known before it stays, and without one `isUnknown` says
 * so.
 */
export function useWaitingPlan() {
  const { enabled, ready } = useFlagStatus(Flag.SHOW_ORG_SETTINGS);
  const { data, isLoading, isFetching, isError, refetch } =
    useGetV2GetPersonalOrganizationContext({
      query: { enabled: enabled === true, retry: false, select: readPlan },
    });
  const isKnown = data?.isKnown === true;
  const plan = useLastKnown(data?.plan ?? null, isKnown);
  return {
    plan: enabled ? plan : null,
    isUnknown: plan === null && (isError || data?.isKnown === false),
    isLoading: !ready || isLoading,
    isFetching,
    /** Organizations are on; nobody starts one while they are off. */
    isOn: enabled === true,
    refetch,
  };
}

function readPlan(response: getV2GetPersonalOrganizationContextResponse) {
  const context = okData(response);
  const plan: WaitingPlan | null = context?.team_plan_ready
    ? {
        name: context.team_plan_organization_name ?? null,
        about: context.team_plan_about ?? null,
        terms: context.team_plan_terms ?? null,
      }
    : null;
  return { plan, isKnown: typeof context?.team_plan_ready === "boolean" };
}
