import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { Button } from "@/components/atoms/Button/Button";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";
import { invitationRowDetail } from "@/services/org-team/invitation-words";

interface Props {
  invitations: UserInvitationResponse[];
  onPick: (invitation: UserInvitationResponse) => void;
  /** Where joining isn't what the list is for. */
  isAside?: boolean;
  isDisabled?: boolean;
}

export function InvitationList({
  invitations,
  onPick,
  isAside = false,
  isDisabled = false,
}: Props) {
  return (
    <ul className="flex flex-col divide-y divide-separator rounded-lg border border-border-base">
      {invitations.map((invitation) => (
        <li
          key={invitation.id}
          className="flex items-center gap-3 px-3 py-2.5 max-md:gap-2 max-md:px-2"
        >
          <OrgTile name={invitation.org_name} size="large" />
          <div className="flex min-w-0 flex-1 flex-col">
            <Text
              variant="body"
              weight="medium"
              className="line-clamp-2 break-words"
            >
              {invitation.org_name} invited you
            </Text>
            <Text variant="small" tone="muted">
              {invitationRowDetail(invitation)}
            </Text>
          </div>
          <Button
            // Inside a form, Enter would press it instead of sending that.
            type="button"
            disabled={isDisabled}
            size="small"
            variant={isAside ? "secondary" : "primary"}
            aria-label={
              isAside
                ? `View the invitation to ${invitation.org_name}`
                : `Join ${invitation.org_name}`
            }
            onClick={() => onPick(invitation)}
          >
            {isAside ? "View invitation" : "Join"}
          </Button>
        </li>
      ))}
    </ul>
  );
}
