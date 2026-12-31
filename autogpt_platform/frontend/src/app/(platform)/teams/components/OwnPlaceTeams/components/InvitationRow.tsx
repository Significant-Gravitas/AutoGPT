import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { Button } from "@/components/atoms/Button/Button";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";
import { DeclineConfirm } from "@/components/contextual/InvitationSheet/components/DeclineConfirm";
import { getInvitationHref } from "@/components/contextual/InvitationSheet/helpers";
import { invitationRowDetail } from "@/services/org-team/invitation-words";

import { PlaceOnCard } from "./PlaceOnCard";
import { useInvitationRow } from "./useInvitationRow";

interface Props {
  invitation: UserInvitationResponse;
}

export function InvitationRow({ invitation }: Props) {
  const {
    isDeclining,
    isSendingDecline,
    refusal,
    declineRef,
    askToDecline,
    handleDecline,
    keepInvitation,
  } = useInvitationRow(invitation);

  return (
    <PlaceOnCard
      picture={<OrgTile name={invitation.org_name} size="large" />}
      name={`${invitation.org_name} invited you`}
      line={invitationRowDetail(invitation)}
    >
      {isDeclining ? (
        <div className="w-full">
          <DeclineConfirm
            isSending={isSendingDecline}
            onDecline={handleDecline}
            onKeep={keepInvitation}
          />
        </div>
      ) : (
        <div ref={declineRef} className="flex items-center gap-2 max-md:w-full">
          <Button
            as="NextLink"
            href={getInvitationHref(invitation.id)}
            size="small"
            className="max-md:flex-1"
            aria-label={`Join ${invitation.org_name}`}
          >
            Join
          </Button>
          <Button
            variant="ghost"
            size="small"
            tone="secondary"
            className="max-md:flex-1"
            aria-label={`Decline the invitation to ${invitation.org_name}`}
            onClick={askToDecline}
          >
            Decline
          </Button>
        </div>
      )}
      {refusal ? (
        <Text variant="small" tone="secondary" role="alert" className="w-full">
          {refusal}
        </Text>
      ) : null}
    </PlaceOnCard>
  );
}
