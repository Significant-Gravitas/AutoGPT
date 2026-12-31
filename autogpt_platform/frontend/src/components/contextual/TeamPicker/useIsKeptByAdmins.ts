import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { OwnerType } from "@/app/api/__generated__/models/ownerType";
import { useOrgTeamStore } from "@/services/org-team/store";

/** A company-wide workflow that only the company's owner and admins may change,
 *  for somebody who is neither. Who may delete one is always those two, so the
 *  server's answer to that says which the viewer is. */
export function useIsKeptByAdmins(
  agent:
    | Pick<LibraryAgent, "owner_type" | "organization_id" | "can_delete">
    | undefined,
) {
  const organization = useOrgTeamStore((state) =>
    state.orgs.find((org) => org.id === agent?.organization_id),
  );
  return (
    agent?.owner_type === OwnerType.ORG &&
    agent.can_delete === false &&
    organization !== undefined &&
    organization.companyWorkflowManagers !== "MEMBERS"
  );
}
