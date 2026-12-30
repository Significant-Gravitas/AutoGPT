import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { InvitedBy } from "@/components/contextual/InvitationSheet/components/InvitedBy";
import { InvitationAnswer } from "@/components/contextual/InvitationSheet/components/InvitationAnswer";
import {
  formatInvitationDay,
  invitedRole,
  joiningMeans,
} from "@/services/org-team/invitation-words";

import type { useOrgInvitePage } from "../useOrgInvitePage";
import { InviteCard, InviteHeading } from "./InviteCard";
import { SignedInAs } from "./SignedInAs";

interface Props {
  page: ReturnType<typeof useOrgInvitePage>;
  details: InvitationDetailsResponse;
}

export function QuestionView({ page, details }: Props) {
  const { org_name, expires_at } = details;
  return (
    <InviteCard>
      <InvitedBy
        orgName={details.org_name}
        sender={details.invited_by}
        line={`invited you as ${invitedRole(details)}`}
      />
      <InviteHeading title={`Join ${org_name}?`}>
        {joiningMeans(org_name, details)}
      </InviteHeading>
      <InvitationAnswer
        orgName={org_name}
        note={
          expires_at
            ? `Not now keeps it open until ${formatInvitationDay(expires_at)}.`
            : ""
        }
        refusal={page.refusal}
        isDeclining={page.isDeclining}
        isJoining={page.isJoining}
        isSendingDecline={page.isSendingDecline}
        onJoin={page.handleJoin}
        onNotNow={page.handleGoHome}
        onAskToDecline={page.askToDecline}
        onDecline={page.handleDecline}
        onKeep={page.keepInvitation}
      />
      <SignedInAs
        email={page.userEmail}
        onSwitchAccount={page.handleSwitchAccount}
      />
    </InviteCard>
  );
}
