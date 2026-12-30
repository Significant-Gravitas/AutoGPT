import { useOrganizationRole } from "./useOrganizationRole";

// Whether to offer the organization's own place: only to its owner and admins.
// It is no right of theirs, as the server takes such work from every member.
export function useCanAddCompanyWide(enabled = true) {
  const role = useOrganizationRole(enabled);
  return Boolean(role?.isOwner || role?.isAdmin);
}
