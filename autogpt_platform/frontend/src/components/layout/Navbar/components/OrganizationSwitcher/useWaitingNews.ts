import { PLAN_READY } from "@/components/contextual/StartOrganization/helpers";
import { useStartOffer } from "@/components/contextual/StartOrganization/useStartOffer";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";
import { useOrganizationPlaces } from "./useOrganizationPlaces";

/** What the orange dot stands for, in words for those who can't see it; null
 *  when nothing waits for the person's answer. */
export function useWaitingNews() {
  const { invitations } = useWaitingInvitations();
  const offer = useStartOffer();
  // The plan's row comes with the list of places, an invitation's without it.
  const hasPlanRow =
    useOrganizationPlaces().listState === "ready" && offer?.kind === "plan";
  const news = [
    invitations.length > 0 && "An invitation is waiting.",
    hasPlanRow && PLAN_READY,
  ].filter(Boolean);
  return news.length > 0 ? news.join(" ") : null;
}
