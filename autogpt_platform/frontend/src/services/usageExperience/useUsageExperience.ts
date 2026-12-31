"use client";

import { useGetSubscriptionStatus } from "@/app/api/__generated__/endpoints/credits/credits";
import { useCopilotUsage } from "@/app/(platform)/copilot/components/UsageLimits/useCopilotUsage";
import { useTrialStatus } from "@/services/trials/useTrialStatus";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { environment } from "@/services/environment";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import {
  isLostOrganizationResponse,
  organizationRefusalMessage,
} from "@/services/org-team/lost-organization";
import { useOrgTeamStore } from "@/services/org-team/store";
import { usePlanScope } from "@/services/org-team/usePlanScope";
import { getUsageBudget } from "./budget";
import { getUsageExperience } from "./helpers";
import { usePlanCheck } from "./usePlanCheck";

/** Whether this install bills: "unknown" while its setting is still loading,
 *  or couldn't be read, so callers don't guess either way. */
export type BillingStatus = "on" | "off" | "unknown";

export type UsageSnapshot = Pick<
  ReturnType<typeof useUsageExperience>,
  "budget" | "usage" | "experience"
>;

/**
 * The usage and plan of the open workspace, or, in a chat, of
 * `organizationId`, the chat's own organization: null for the person's own.
 */
export function useUsageExperience(organizationId?: string | null) {
  const isChat = organizationId !== undefined;
  const hasOpenOrg = useOrgTeamStore((state) => state.activeOrgID !== null);
  const scope = usePlanScope(organizationId);
  // Null names the person's own, whichever organization is open.
  const planScope = organizationId === null && hasOpenOrg ? "personal" : scope;
  const isTeamOrg = planScope === "team";
  // In a team organization the usage answers for its plan; the person's own
  // plan and trial say nothing about it, nor about a chat in an organization
  // that isn't, or isn't yet, among theirs.
  const readsOwnPlan = isChat
    ? planScope === "personal" ||
      (planScope === "unknown" && organizationId === null)
    : !isTeamOrg;
  const usage = useCopilotUsage(organizationId);
  const trial = useTrialStatus({ enabled: readsOwnPlan });
  const trialData = readsOwnPlan ? trial.data : undefined;
  const subscription = useGetSubscriptionStatus({
    query: {
      enabled: readsOwnPlan,
      // The full-page plan picker goes by this answer, so a notice that
      // appears mid-work doesn't ask for it again.
      refetchOnMount: false,
      select: (response) =>
        response.status === 200 ? response.data : undefined,
    },
  });
  const subscriptionData = readsOwnPlan ? subscription.data : undefined;
  const plan = usePlanCheck({
    enabled: readsOwnPlan,
    usageTier: usage.data?.tier,
    subscriptionTier: subscriptionData?.tier,
    isSubscriptionLoading: subscription.isLoading,
  });
  const payment = usePlatformPayment();
  const isBillingEnabled = payment.isPaymentEnabled;
  // The hosted platform always bills (`useIsBillingEnabled`), so its billing
  // page is there before, or without, the setting's answer.
  const billingStatus: BillingStatus =
    environment.isCloud() || isBillingEnabled
      ? "on"
      : payment.isResolved && !payment.isError
        ? "off"
        : "unknown";
  const experience = getUsageExperience(usage.data, trialData, plan.tier, {
    isTeamPlan: isTeamOrg,
    isPlanRequired: isBillingEnabled,
    offersPlans: planScope === "personal",
  });
  // Whether a team with no plan needs one or only waits for its usage to
  // refresh turns on this setting, so not knowing it is not "payments off".
  const asksPayment = isTeamOrg && experience.tier === "NO_TIER";
  const trialUnavailable =
    readsOwnPlan &&
    experience.tier === "TRIAL" &&
    (trial.isError || !trialData);
  const refusal = usage.error instanceof ApiError ? usage.error : null;
  const isOrganizationLost =
    isChat &&
    refusal !== null &&
    isLostOrganizationResponse(refusal.status, refusal.response);
  return {
    experience,
    budget: getUsageBudget(usage.data),
    usage: usage.data,
    trial: trialData,
    subscription: subscriptionData,
    isBillingEnabled,
    billingStatus,
    // Why the chat's organization won't say: the person isn't in it any more,
    // or it was deleted. Asking again can't help.
    lostOrganizationMessage: isOrganizationLost
      ? organizationRefusalMessage(refusal.status, refusal.response)
      : undefined,
    isLoading:
      usage.isLoading ||
      plan.isChecking ||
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
        ...(readsOwnPlan
          ? [
              trial.refetch({ throwOnError }),
              subscription.refetch({ throwOnError }),
            ]
          : []),
      ]),
  };
}
