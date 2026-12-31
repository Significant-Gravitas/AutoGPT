import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";

/**
 * The team plan AutoGPT set up for the person, which starts with their
 * organization. The server's "unknown" and an answer that never came count as
 * none; whoever acts on it asks again first.
 */
export function useWaitingPlan() {
  const { enabled, ready } = useFlagStatus(Flag.SHOW_ORG_SETTINGS);
  const { data, isLoading, refetch } = useGetV2GetPersonalOrganizationContext({
    query: {
      enabled: enabled === true,
      retry: 1,
      select: (response) => {
        const context = okData(response);
        if (!context?.team_plan_ready) return null;
        return {
          name: context.team_plan_organization_name ?? null,
          about: context.team_plan_about ?? null,
          terms: context.team_plan_terms ?? null,
        };
      },
    },
  });
  return {
    plan: (enabled && data) || null,
    isLoading: !ready || isLoading,
    /** Organizations are on; nobody starts one while they are off. */
    isOn: enabled === true,
    refetch,
  };
}

export type WaitingPlan = NonNullable<
  ReturnType<typeof useWaitingPlan>["plan"]
>;
