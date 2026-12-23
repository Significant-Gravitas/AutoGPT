import { useQuery, useQueryClient } from "@tanstack/react-query";
import { getGetV2GetCopilotUsageQueryKey } from "@/app/api/__generated__/endpoints/chat/chat";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";

const NO_PLAN = "NO_TIER";

interface Args {
  enabled: boolean;
  usageTier?: string | null;
  subscriptionTier?: string | null;
  isSubscriptionLoading: boolean;
}

/**
 * The person's plan, when it ends or starts while the page is open. The usage
 * decides whether there is one: it is read every 30 seconds, the subscription
 * rarely. Right after a purchase the usage can be the older answer, so when it
 * says there is no plan and the subscription names one, it is read once more.
 * The subscription isn't, because the full-page plan picker goes by it and
 * would open over what the person is doing.
 */
export function usePlanCheck({
  enabled,
  usageTier,
  subscriptionTier,
  isSubscriptionLoading,
}: Args) {
  const queryClient = useQueryClient();
  const userID = useAuthStore((state) => state.user?.id);
  const disagrees =
    enabled &&
    Boolean(usageTier && subscriptionTier) &&
    (usageTier === NO_PLAN) !== (subscriptionTier === NO_PLAN);
  const isDoubted = disagrees && usageTier === NO_PLAN;
  // One check for the page, which reads every copy of the usage on it.
  const check = useQuery({
    queryKey: ["plan-check", userID, isDoubted],
    queryFn: async () => {
      await queryClient.refetchQueries({
        queryKey: getGetV2GetCopilotUsageQueryKey(),
        type: "active",
      });
      return true;
    },
    enabled: isDoubted,
    staleTime: Infinity,
    // Forgotten once the two agree, so a later doubt is checked again.
    gcTime: 0,
  });
  // Until the subscription answers, it may yet name a plan.
  const isUnconfirmed =
    enabled && usageTier === NO_PLAN && isSubscriptionLoading;
  return {
    tier: disagrees ? usageTier : subscriptionTier,
    isChecking: isUnconfirmed || (isDoubted && check.isPending),
  };
}
