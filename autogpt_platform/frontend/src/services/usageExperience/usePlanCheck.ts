import { useQuery } from "@tanstack/react-query";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";

const NO_PLAN = "NO_TIER";

interface Args {
  enabled: boolean;
  organizationId?: string | null;
  usageTier?: string | null;
  subscriptionTier?: string | null;
  /** Reads the usage and the plan again. */
  readAgain: () => Promise<unknown>;
}

/**
 * The person's plan, when it ends or starts between the usage read and the
 * subscription read. Either answer can be the older one, so when only one of
 * them says there is no plan, both are read again, once. If they still
 * disagree, the usage's answer stands: it decides whether a message is sent.
 */
export function usePlanCheck({
  enabled,
  organizationId,
  usageTier,
  subscriptionTier,
  readAgain,
}: Args) {
  const userID = useAuthStore((state) => state.user?.id);
  const disagrees =
    enabled &&
    Boolean(usageTier && subscriptionTier) &&
    (usageTier === NO_PLAN) !== (subscriptionTier === NO_PLAN);
  // One check for every notice on the page. It is forgotten once the answers
  // agree, so a later disagreement is checked again.
  const check = useQuery({
    queryKey: [
      "plan-check",
      userID,
      organizationId,
      disagrees && [usageTier, subscriptionTier],
    ],
    queryFn: async () => {
      await readAgain();
      return true;
    },
    enabled: disagrees,
    staleTime: Infinity,
    gcTime: 0,
  });
  return {
    tier: disagrees ? usageTier : subscriptionTier,
    isChecking: disagrees && check.isPending,
  };
}
