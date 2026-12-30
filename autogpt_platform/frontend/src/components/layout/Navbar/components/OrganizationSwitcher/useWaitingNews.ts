import { PLAN_READY } from "@/components/contextual/StartOrganization/useStartOffer";
import { useWaitingPlan } from "@/components/contextual/StartOrganization/useWaitingPlan";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

/** What the orange dot stands for, in words for those who can't see it; null
 *  when nothing waits for the person's answer. */
export function useWaitingNews() {
  const { invitations } = useWaitingInvitations();
  const { plan } = useWaitingPlan();
  const news = [
    invitations.length > 0 && "An invitation is waiting.",
    plan && PLAN_READY,
  ].filter(Boolean);
  return news.length > 0 ? news.join(" ") : null;
}
