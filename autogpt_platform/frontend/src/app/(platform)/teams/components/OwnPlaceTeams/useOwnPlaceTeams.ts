import { useStartOffer } from "@/components/contextual/StartOrganization/useStartOffer";
import { useWaitingPlan } from "@/components/contextual/StartOrganization/useWaitingPlan";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

export function useOwnPlaceTeams() {
  const { organizations } = useOrganizationPlaces();
  const { invitations, isLoading: isLoadingInvitations } =
    useWaitingInvitations();
  const { isLoading: isLoadingPlan } = useWaitingPlan();
  const { isPending: isLoadingPayment } = usePlatformPayment();
  const offer = useStartOffer();
  const hasOrganization = organizations.length > 0;
  const hasPlan = offer?.kind === "plan";
  const hasRows = invitations.length > 0 || hasPlan || hasOrganization;
  // The way in for somebody who has no other.
  const ask = hasRows ? null : offer;

  return {
    organizations,
    invitations,
    hasOrganization,
    hasPlan,
    ask,
    isLoading: isLoadingInvitations || isLoadingPlan || isLoadingPayment,
    isEmpty: !hasRows && ask === null,
  };
}
