"use client";

import { useGetSubscriptionStatus } from "@/app/api/__generated__/endpoints/credits/credits";
import { useCopilotUsage } from "@/app/(platform)/copilot/components/UsageLimits/useCopilotUsage";
import { useTrialStatus } from "@/services/trials/useTrialStatus";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { usePlanScope } from "@/services/org-team/usePlanScope";
import { getUsageBudget } from "./budget";
import { getUsageExperience } from "./helpers";

export type UsageSnapshot = Pick<
  ReturnType<typeof useUsageExperience>,
  "budget" | "usage" | "experience"
>;

export function useUsageExperience() {
  // In a team organization the usage answers for its plan; the person's own
  // plan and trial say nothing about it.
  const planScope = usePlanScope();
  const isTeamOrg = planScope === "team";
  const usage = useCopilotUsage();
  const trial = useTrialStatus({ enabled: !isTeamOrg });
  const trialData = isTeamOrg ? undefined : trial.data;
  const subscription = useGetSubscriptionStatus({
    query: {
      enabled: !isTeamOrg,
      select: (response) =>
        response.status === 200 ? response.data : undefined,
    },
  });
  const subscriptionData = isTeamOrg ? undefined : subscription.data;
  const payment = usePlatformPayment();
  const isBillingEnabled = payment.isPaymentEnabled;
  const experience = getUsageExperience(
    usage.data,
    trialData,
    subscriptionData?.tier,
    {
      isTeamPlan: isTeamOrg,
      isPlanRequired: isBillingEnabled,
      offersPlans: planScope === "personal",
    },
  );
  // Whether a team with no plan needs one or only waits for its usage to
  // refresh turns on this setting, so not knowing it is not "payments off".
  const asksPayment = isTeamOrg && experience.tier === "NO_TIER";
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
      usage.isLoading ||
      (experience.tier === "TRIAL" && trial.isLoading) ||
      (asksPayment && payment.isPending),
    isError:
      usage.isError ||
      (!usage.isLoading && !usage.data) ||
      trialUnavailable ||
      (asksPayment && payment.isError),
    retry: (throwOnError = false) =>
      Promise.all([
        usage.refetch({ throwOnError }),
        ...(payment.isError ? [payment.retry({ throwOnError })] : []),
        ...(isTeamOrg
          ? []
          : [
              trial.refetch({ throwOnError }),
              subscription.refetch({ throwOnError }),
            ]),
      ]),
  };
}
