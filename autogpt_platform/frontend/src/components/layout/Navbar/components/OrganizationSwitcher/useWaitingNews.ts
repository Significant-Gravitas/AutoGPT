import { PLAN_READY } from "@/components/contextual/StartOrganization/helpers";
import { useStartOffer } from "@/components/contextual/StartOrganization/useStartOffer";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

/** What the orange dot stands for, in words for those who can't see it; null
 *  when nothing waits for the person's answer. */
export function useWaitingNews() {
  const { invitations } = useWaitingInvitations();
  const offer = useStartOffer();
  const news = [
    invitations.length > 0 && "An invitation is waiting.",
    offer?.kind === "plan" && PLAN_READY,
  ].filter(Boolean);
  return news.length > 0 ? news.join(" ") : null;
}
