import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrganizationRole } from "./useOrganizationRole";

/** Whether the viewer may add and change the workflows of a whole company, the
 *  open one when `organizationId` is left out: its owner and admins may, and
 *  every member where its setting says so. The server decides; this is what to
 *  offer. */
export function useCanAddCompanyWide(
  enabled = true,
  organizationId?: string | null,
) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const orgId = organizationId === undefined ? activeOrgID : organizationId;
  const organization = useOrgTeamStore((state) =>
    state.orgs.find((org) => org.id === orgId),
  );
  const { role, hasFailed, retry } = useOrganizationRole(enabled, orgId);
  const isCompany = enabled && organization?.isPersonal === false;
  const isOpenToMembers =
    isCompany && organization.companyWorkflowManagers === "MEMBERS";
  const needsRole = isCompany && !isOpenToMembers;
  const canAddCompanyWide =
    isOpenToMembers || (needsRole && Boolean(role?.isOwner || role?.isAdmin));
  const roleFailed = needsRole && hasFailed;
  return {
    canAddCompanyWide,
    /** Not known yet: the organization or the viewer's role is on its way. */
    isPending:
      enabled &&
      orgId !== null &&
      (organization ? needsRole && !role && !roleFailed : !isLoaded),
    /** Its owner and admins alone may, and the viewer isn't known to be one. */
    isRefused: needsRole && !canAddCompanyWide && (role !== null || roleFailed),
    role,
    hasFailed: roleFailed,
    retry,
  };
}
