import { useBillingState } from "@/hooks/useBillingState";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";

// Billing, credits and paywall UI, by the rule in `useBillingState`: always on
// a cloud build, and on a self-hosted install once payments are turned on.
export function useIsBillingEnabled() {
  return useBillingState() === "on";
}

// For gating a whole route: ``isResolved`` stays false until the backend has
// answered, so a self-hosted install that turns payments on is not sent to a
// 404 before the answer arrives. A cloud build needs no answer.
export function useBillingStatus() {
  const { isResolved } = usePlatformPayment();
  const isBillingEnabled = useBillingState() === "on";
  return { isBillingEnabled, isResolved: isBillingEnabled || isResolved };
}
