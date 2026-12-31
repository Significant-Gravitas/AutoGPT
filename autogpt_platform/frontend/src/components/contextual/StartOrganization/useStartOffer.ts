import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { useCanCreateOrganization } from "@/services/org-team/useCanCreateOrganization";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

import { useWaitingPlan } from "./useWaitingPlan";

export const PLAN_READY = "Your team plan is ready.";

export interface StartOffer {
  kind: "plain" | "plan" | "ask";
  name: string;
  line?: string;
}

/**
 * What the ways to start an organization offer the person: to create it, with
 * the plan that waits for them or on a server without payments, or to ask for
 * a plan. Nothing while that isn't known, for whoever may not create one on
 * such a server, and for the invited, who have an organization to join.
 */
export function useStartOffer(): StartOffer | null {
  const { isPaymentEnabled, isResolved, isError } = usePlatformPayment();
  const { plan, isUnknown, isLoading } = useWaitingPlan();
  const { invitations, isLoading: isLoadingInvitations } =
    useWaitingInvitations();
  const canCreate = useCanCreateOrganization();

  if (!isResolved || isError || isLoading) return null;
  if (!isPaymentEnabled) {
    return canCreate ? { kind: "plain", name: "Create organization" } : null;
  }
  if (plan) {
    return {
      kind: "plan",
      name: "Create organization",
      line: PLAN_READY,
    };
  }
  if (isUnknown || isLoadingInvitations || invitations.length > 0) return null;
  return {
    kind: "ask",
    name: "Ask for a team plan",
    line: "To work with other people. We set it up with you.",
  };
}
