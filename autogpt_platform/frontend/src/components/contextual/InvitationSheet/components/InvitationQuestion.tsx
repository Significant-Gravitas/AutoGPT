import type { ComponentProps } from "react";

import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";
import {
  formatInvitationDay,
  invitedRole,
  joiningMeans,
} from "@/services/org-team/invitation-words";

import { InvitationAnswer } from "./InvitationAnswer";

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
      <div className="flex items-center gap-3">
        <OrgTile name={org_name} size="large" />
        <div className="flex min-w-0 flex-col">
          <Text
            variant="body"
            weight="medium"
            tone="primary"
            className="break-words"
          >
            {org_name}
          </Text>
          <Text variant="small" tone="secondary">
            invited you as {invitedRole(invitation)}
          </Text>
        </div>
      </div>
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
