"use client";

import { useGetSubscriptionStatus } from "@/app/api/__generated__/endpoints/credits/credits";
import { useCopilotUsage } from "@/app/(platform)/copilot/components/UsageLimits/useCopilotUsage";
import { useTrialStatus } from "@/services/trials/useTrialStatus";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { environment } from "@/services/environment";
import { getUsageBudget } from "./budget";
import { getUsageExperience } from "./helpers";

export type UsageSnapshot = Pick<
  ReturnType<typeof useUsageExperience>,
  "budget" | "usage" | "experience"
>;

export function useUsageExperience() {
  const usage = useCopilotUsage();
  const trial = useTrialStatus();
  const subscription = useGetSubscriptionStatus({
    query: {
      select: (response) =>
        response.status === 200 ? response.data : undefined,
    },
  });
  const {
    isPaymentEnabled,
    isResolved: isBillingResolved,
    isError: paymentError,
    refetch: refetchBilling,
  } = usePlatformPayment();
  // The hosted platform always has billing. Self-hosted follows the server
  // setting, and stays unknown while that setting is loading or failed.
  const isBillingEnabled = environment.isCloud() || isPaymentEnabled;
  const isBillingError = !isBillingEnabled && paymentError;
  const experience = getUsageExperience(
    usage.data,
    trial.data,
    subscription.data?.tier,
  );
  const trialUnavailable =
    experience.tier === "TRIAL" && (trial.isError || !trial.data);
  return {
    experience,
    budget: getUsageBudget(usage.data),
    usage: usage.data,
    trial: trial.data,
    subscription: subscription.data,
    isBillingEnabled,
    // Billing is off only when the server said so. A failed config request
    // (or one still in flight) leaves it unknown, which is not the same.
    isBillingUnknown:
      !isBillingEnabled && (!isBillingResolved || isBillingError),
    isBillingError: !isBillingEnabled && isBillingError,
    isLoading:
      usage.isLoading || (experience.tier === "TRIAL" && trial.isLoading),
    isError:
      usage.isError || (!usage.isLoading && !usage.data) || trialUnavailable,
    retry: (throwOnError = false) =>
      Promise.all([
        usage.refetch({ throwOnError }),
        trial.refetch({ throwOnError }),
        subscription.refetch({ throwOnError }),
        // A billing refetch failure must not reject the usage refresh: the
        // composer unlocks from usage, trial and subscription, not from plans.
        isBillingError
          ? refetchBilling({ throwOnError: false }).catch(() => undefined)
          : undefined,
      ]),
  };
}
