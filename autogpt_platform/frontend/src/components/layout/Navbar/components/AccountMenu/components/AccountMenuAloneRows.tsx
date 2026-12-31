import { useCanCreateOrganization } from "@/services/org-team/useCanCreateOrganization";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";
import { CreateOrganizationRow } from "../../OrganizationSwitcher/components/CreateOrganizationRow";
import { InvitationRows } from "../../OrganizationSwitcher/components/InvitationRows";

interface Props {
  onPick: () => void;
}

/** The ways into an organization for somebody in none, on a phone: with no
 *  chip there, only the menu has them. */
export function AccountMenuAloneRows({ onPick }: Props) {
  const { invitations } = useWaitingInvitations();
  const canCreate = useCanCreateOrganization();
  if (invitations.length === 0 && !canCreate) return null;
  return (
    <>
      <div className="mx-3 my-1 h-px bg-surface-active" />
      <div className="px-2 py-1">
        <InvitationRows onPick={onPick} />
        <CreateOrganizationRow />
      </div>
    </>
  );
}
