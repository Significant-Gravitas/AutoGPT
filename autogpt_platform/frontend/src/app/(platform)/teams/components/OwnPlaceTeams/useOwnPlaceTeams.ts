import { useStartOffer } from "@/components/contextual/StartOrganization/useStartOffer";
import { useWaitingPlan } from "@/components/contextual/StartOrganization/useWaitingPlan";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { useCanCreateOrganization } from "@/services/org-team/useCanCreateOrganization";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

export function useOwnPlaceTeams() {
  const { organizations } = useOrganizationPlaces();
  const { invitations, isLoading: isLoadingInvitations } =
    useWaitingInvitations();
  const { isLoading: isLoadingPlan } = useWaitingPlan();
  const { isPending: isLoadingPayment } = usePlatformPayment();
  const canCreate = useCanCreateOrganization();
  const offer = useStartOffer();
  const hasOrganization = organizations.length > 0;
  const hasPlan = offer?.kind === "plan";
  const hasRows = invitations.length > 0 || hasPlan || hasOrganization;
  const ask = canCreate && !hasRows ? offer : null;

  return {
    organizations,
    invitations,
    hasOrganization,
    hasPlan,
    // The way in for somebody who has no other.
    ask,
    isLoading: isLoadingInvitations || isLoadingPlan || isLoadingPayment,
    isEmpty: !hasRows && ask === null,
  };
}
