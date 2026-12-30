import type { ComponentProps } from "react";

import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { Text } from "@/components/atoms/Text/Text";
import {
  formatInvitationDay,
  invitedRole,
  joiningMeans,
} from "@/services/org-team/invitation-words";

import { InvitationAnswer } from "./InvitationAnswer";
import { InvitedBy } from "./InvitedBy";

interface Props
  extends Omit<
    ComponentProps<typeof InvitationAnswer>,
    "orgName" | "note" | "isStackedOnPhone"
  > {
  invitation: UserInvitationResponse;
}

export function InvitationQuestion({ invitation, ...answer }: Props) {
  const { org_name } = invitation;
  return (
    <div className="flex flex-col gap-4">
      <InvitedBy
        orgName={org_name}
        sender={invitation.invited_by ?? null}
        line={`invited you as ${invitedRole(invitation)}`}
      />
      <Text variant="body" tone="secondary" className="break-words">
        {joiningMeans(org_name, invitation)} Your own work stays yours, and you
        can switch between the two at any time.
      </Text>
      <InvitationAnswer
        orgName={org_name}
        note={`Open until ${formatInvitationDay(invitation.expires_at)}.`}
        isStackedOnPhone
        {...answer}
      />
    </div>
  );
}
