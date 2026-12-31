import { useCanCreateOrganization } from "@/services/org-team/useCanCreateOrganization";
import { CreateOrganizationRow } from "../../OrganizationSwitcher/components/CreateOrganizationRow";

/** The way into an organization for somebody in none, on a phone. */
export function AccountMenuCreateRow() {
  if (!useCanCreateOrganization()) return null;
  return (
    <>
      <div className="mx-3 my-1 h-px bg-surface-active" />
      <div className="px-2 py-1">
        <CreateOrganizationRow />
      </div>
    </>
  );
}
