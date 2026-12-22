"use client";

import { useGetSubscriptionStatus } from "@/app/api/__generated__/endpoints/credits/credits";
import { useCopilotUsage } from "@/app/(platform)/copilot/components/UsageLimits/useCopilotUsage";
import { useTrialStatus } from "@/services/trials/useTrialStatus";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { useActiveOrgWallet } from "@/services/org-team/useActiveOrgWallet";
import { getUsageBudget } from "./budget";
import { getUsageExperience } from "./helpers";

export type UsageSnapshot = Pick<
  ReturnType<typeof useUsageExperience>,
  "budget" | "usage" | "experience"
>;

export function useUsageExperience() {
  // In a team organization the usage answers for its plan; the person's own
  // plan and trial say nothing about it.
  const { isTeamOrg } = useActiveOrgWallet();
  const usage = useCopilotUsage();
  const trial = useTrialStatus();
  const trialData = isTeamOrg ? undefined : trial.data;
  const subscription = useGetSubscriptionStatus({
    query: {
      enabled: !isTeamOrg,
      select: (response) =>
        response.status === 200 ? response.data : undefined,
    },
  });
  const subscriptionData = isTeamOrg ? undefined : subscription.data;
  const { isPaymentEnabled: isBillingEnabled } = usePlatformPayment();
  const experience = getUsageExperience(
    usage.data,
    trialData,
    subscriptionData?.tier,
    { isTeamPlan: isTeamOrg, isPlanRequired: isBillingEnabled },
  );
  const trialUnavailable =
    experience.tier === "TRIAL" && (trial.isError || !trialData);
  return {
    experience,
    budget: getUsageBudget(usage.data),
    usage: usage.data,
    trial: trialData,
    subscription: subscriptionData,
    isBillingEnabled,
    isLoading:
      usage.isLoading || (experience.tier === "TRIAL" && trial.isLoading),
    isError:
      usage.isError || (!usage.isLoading && !usage.data) || trialUnavailable,
    retry: (throwOnError = false) =>
      Promise.all([
        usage.refetch({ throwOnError }),
        ...(isTeamOrg
          ? []
          : [
              trial.refetch({ throwOnError }),
              subscription.refetch({ throwOnError }),
            ]),
      ]),
  };
}
