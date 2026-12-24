import {
  PAYWALL_TOAST_KEY,
  PaywallToastAction,
  PaywallToastDescription,
} from "@/components/contextual/PaywallToast/PaywallToast";
import {
  isPaywallError,
  PAYWALL_TOAST_DURATION_MS,
} from "@/components/contextual/PaywallToast/helpers";
import { paywallDetail } from "@/components/contextual/PaywallToast/paywall-detail";
import { toast } from "@/components/molecules/Toast/use-toast";
import { describeSendFailure } from "../components/ChatInput/helpers";
import { SentNowError } from "../components/SendAtReset/helpers";
import { ReportedSendError } from "./reportedSendError";

interface Args {
  title: string;
  error: unknown;
  /** Complete user-facing copy when the raw error would misstate recovery. */
  description?: string;
  /** Lowercase clause saying where the user's text went. */
  recovery: string;
  /** Replaces `recovery` on the paywall toast when `recovery` tells the user
   *  to retry, which can't succeed until they have a plan. */
  paywallRecovery?: string;
  /** The chat's own organization, whose plan a refusal is about; the open
   *  one when it isn't given. */
  organizationId?: string | null;
}

/** The single toast for a send that failed. Every send path reports through
 *  here so one failure is one toast. */
export function toastSendFailure({
  title,
  error,
  description,
  recovery,
  paywallRecovery = recovery,
  organizationId,
}: Args) {
  // A send Send at reset made at once fails the way that send did.
  const failure = error instanceof SentNowError ? error.cause : error;
  if (failure instanceof ReportedSendError) return;
  if (isPaywallError(failure)) {
    toast({
      title: "Sending needs an active plan",
      description: (
        <PaywallToastDescription
          recovery={paywallRecovery}
          detail={paywallDetail(failure)}
          organizationId={organizationId}
        />
      ),
      variant: "destructive",
      duration: PAYWALL_TOAST_DURATION_MS,
      replaceKey: PAYWALL_TOAST_KEY,
      action: <PaywallToastAction organizationId={organizationId} />,
    });
    return;
  }
  toast({
    title,
    description: description ?? describeSendFailure(failure, recovery),
    variant: "destructive",
  });
}
