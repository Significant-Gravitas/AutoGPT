import { useStartOffer } from "@/components/contextual/StartOrganization/useStartOffer";
import { useWaitingInvitations } from "@/services/org-team/useWaitingInvitations";
import { StartOrganizationRow } from "../../OrganizationSwitcher/components/StartOrganizationRow";
import { InvitationRows } from "../../OrganizationSwitcher/components/InvitationRows";

interface Props {
  onPick: () => void;
  /** Opens the dialog that starts an organization. */
  onStart: () => void;
}

/** The ways into an organization for somebody in none, on a phone: with no
 *  chip there, only the menu has them. */
export function AccountMenuAloneRows({ onPick, onStart }: Props) {
  const { invitations } = useWaitingInvitations();
  const offer = useStartOffer();
  if (invitations.length === 0 && !offer) return null;
  return (
    <>
      <div className="mx-3 my-1 h-px bg-surface-active" />
      <div className="px-2 py-1">
        <InvitationRows onPick={onPick} />
        <StartOrganizationRow onStart={onStart} />
      </div>
    </>
  );
}
