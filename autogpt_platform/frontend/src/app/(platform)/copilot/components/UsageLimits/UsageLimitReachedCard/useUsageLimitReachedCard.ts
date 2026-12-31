import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { getResetWait } from "@/services/usageExperience/budget";
import { useUsageActions } from "@/services/usageExperience/useUsageActions";
import { useChatUsageOrganization } from "../../../ChatUsageOrganizationContext";
import type { ProviderFailure } from "../../../providerFailure";
import { useProviderLimitDialog } from "../../ProviderLimitDialog/useProviderLimitDialog";
import type { useRateLimitRefresh } from "../../RateLimitResetDialog/useRateLimitRefresh";

export interface UsageNoticeContext {
  sessionID?: string | null;
  failure?: ProviderFailure | null;
  onDismiss?: () => void;
  refresh?: Pick<
    ReturnType<typeof useRateLimitRefresh>,
    "checking" | "failed" | "refresh"
  >;
}
const dismissNothing = () => undefined;
export function useUsageLimitReachedCard({
  sessionID = null,
  failure = null,
  onDismiss = dismissNothing,
  refresh,
}: UsageNoticeContext = {}) {
  const organizationId = useChatUsageOrganization();
  const state = useUsageActions(organizationId);
  const payment = usePlatformPayment();
  const platformCap: ProviderFailure | null =
    sessionID && state.experience.blocked && !state.isError
      ? {
          kind: "usage_limit",
          message: "Usage limit reached",
          authProvider: "platform",
          credentialId: null,
          resetsAt: null,
          retryable: false,
          reconnectFixesIt: false,
        }
      : null;
  const provider = useProviderLimitDialog({
    failure: failure ?? platformCap,
    sessionId: sessionID,
    onDismiss,
  });
  const isError = state.isError || !!refresh?.failed || !!refresh?.checking;
  // Only an answer that says so counts as "billing off": while the setting is
  // still loading, or couldn't be read, billing is neither on nor off.
  const isBillingOff =
    payment.isResolved && !payment.isError && !state.isBillingEnabled;
  return {
    ...state,
    organizationId,
    isLoading: state.isLoading && !refresh?.checking && !refresh?.failed,
    isError,
    isBillingOff,
    wait: isError ? null : getResetWait(state.budget),
    isRefreshing: !!refresh?.checking,
    retry: refresh?.refresh ?? state.retry,
    alternative: sessionID ? provider.alternative : null,
    continueHere: provider.continueHere,
    isSwitching: provider.isSwitching,
  };
}
