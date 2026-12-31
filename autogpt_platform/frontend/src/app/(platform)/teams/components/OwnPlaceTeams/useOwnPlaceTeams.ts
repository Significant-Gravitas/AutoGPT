import { useGetV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { useCanCreateOrganization } from "@/services/org-team/useCanCreateOrganization";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";

export function useOwnPlaceTeams() {
  const { organizations } = useOrganizationPlaces();
  const { invitations, isLoading: isLoadingInvitations } =
    useWaitingInvitations();
  const hasOrganization = organizations.length > 0;
  const mayAsk = !isLoadingInvitations && !hasOrganization;
  const isNothingWaiting = mayAsk && invitations.length === 0;
  const canCreate = useCanCreateOrganization({ enabled: isNothingWaiting });
  const { isLoading: isLoadingAccess } = useGetV2GetPersonalOrganizationContext(
    { query: { enabled: isNothingWaiting } },
  );

  return {
    organizations,
    invitations,
    hasOrganization,
    canCreate: isNothingWaiting && canCreate,
    isLoading: isLoadingInvitations || isLoadingAccess,
    isEmpty: isNothingWaiting && !canCreate,
  };
}
