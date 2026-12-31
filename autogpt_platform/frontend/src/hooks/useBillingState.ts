import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { environment } from "@/services/environment";

/** Whether this install bills: "unknown" while its setting is still loading,
 *  or couldn't be read, so callers don't guess either way. */
export type BillingState = "on" | "off" | "unknown";

// The one billing rule. The hosted platform (a cloud build) always bills, so
// its billing page is there before, or without, the setting's answer. A
// self-hosted install has no Stripe and no credit ledger by default, so it
// bills only once its operator turns payments on with the backend's
// ENABLE_PLATFORM_PAYMENT.
export function useBillingState(): BillingState {
  const { isPaymentEnabled, isResolved, isPending, isError } =
    usePlatformPayment();
  if (environment.isCloud() || isPaymentEnabled) return "on";
  // A retry after a failure is pending again but still counts as fetched,
  // so isPending, not isResolved alone, says the answer is in.
  return isResolved && !isPending && !isError ? "off" : "unknown";
}
