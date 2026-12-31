import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { useCanCreateOrganization } from "@/services/org-team/useCanCreateOrganization";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

import { needsPlan, START_OFFERS, type StartOffer } from "./helpers";
import { useWaitingPlan } from "./useWaitingPlan";

/**
 * What the ways to start an organization offer the person: to create it, with
 * the plan that waits for them or on a server without payments, or to ask for
 * a plan. Nothing while it isn't known whether one waits, for whoever may not
 * create one on such a server, and for the invited, who have an organization
 * to join.
 */
export function useStartOffer(): StartOffer | null {
  const payment = usePlatformPayment();
  const { plan, isUnknown, isLoading } = useWaitingPlan();
  const { invitations, isLoading: isLoadingInvitations } =
    useWaitingInvitations();
  const canCreate = useCanCreateOrganization();

  if (!payment.isResolved || isLoading) return null;
  if (!needsPlan(payment)) return canCreate ? START_OFFERS.plain : null;
  if (plan) return START_OFFERS.plan;
  if (isUnknown || isLoadingInvitations || invitations.length > 0) return null;
  return START_OFFERS.ask;
}
