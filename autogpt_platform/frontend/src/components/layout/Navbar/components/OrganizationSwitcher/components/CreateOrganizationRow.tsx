import { Icon } from "@/components/atoms/Icon/Icon";
import { CreateOrgDialog } from "@/components/contextual/CreateOrgDialog/CreateOrgDialog";
import { useCanCreateOrganization } from "@/services/org-team/useCanCreateOrganization";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { PlaceRow } from "./PlaceRow";

export function CreateOrganizationRow() {
  const [isCreateOpen, setIsCreateOpen] = useState(false);
  // Access inherited through someone else's organization lets the account
  // switch organizations, not create one: the backend would refuse it.
  const canCreateOrganization = useCanCreateOrganization();
  if (!canCreateOrganization) return null;

  return (
    <>
      <PlaceRow
        picture={
          <span className="flex size-8 shrink-0 items-center justify-center rounded-lg border border-dashed border-border-strong">
            <Icon icon={PlusSignIcon} size={16} tone="body" />
          </span>
        }
        name="Create organization"
        onClick={() => setIsCreateOpen(true)}
        data-testid="create-organization-button"
      />
      <CreateOrgDialog open={isCreateOpen} onOpenChange={setIsCreateOpen} />
    </>
  );
}
