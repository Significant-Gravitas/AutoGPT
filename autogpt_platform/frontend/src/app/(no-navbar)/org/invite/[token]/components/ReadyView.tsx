import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { AuthCard } from "@/components/auth/AuthCard";
import { VerifyEmailAction } from "@/components/auth/VerifyEmailAction/VerifyEmailAction";
import { needsVerifiedEmail } from "@/services/org-team/invitation-refusal";
import { invitedRole } from "@/services/org-team/invitation-words";

import { SignedInAs } from "./SignedInAs";

interface Props {
  details: InvitationDetailsResponse;
  userEmail: string | null;
  invitePath: string;
  refusal: string | null;
  isAccepting: boolean;
  isDeclining: boolean;
  onAccept: () => void;
  onDecline: () => void;
  onSwitchAccount: () => void;
}

export function ReadyView({
  details,
  userEmail,
  invitePath,
  refusal,
  isAccepting,
  isDeclining,
  onAccept,
  onDecline,
  onSwitchAccount,
}: Props) {
  const isBusy = isAccepting || isDeclining;
  return (
    <AuthCard title={`Join ${details.org_name}`} size="roomy">
      <div className="flex w-full flex-col items-center gap-6">
        <Text variant="body" tone="muted" className="text-center">
          {details.invited_by ?? "Someone"} invited you to join{" "}
          {details.org_name} on AutoGPT as {invitedRole(details)}.
        </Text>
        <Text variant="small" tone="muted" className="text-center">
          Once you join, you can switch to {details.org_name} from the account
          menu and work there with its members.
        </Text>
        {refusal ? (
          <Text
            variant="small"
            tone="danger"
            role="alert"
            className="text-center"
          >
            {refusal}
          </Text>
        ) : null}
        {userEmail && needsVerifiedEmail(refusal) ? (
          <VerifyEmailAction email={userEmail} next={invitePath} />
        ) : null}
        <div className="flex w-full flex-col gap-3 sm:flex-row">
          <Button
            className="w-full"
            onClick={onAccept}
            loading={isAccepting}
            disabled={isBusy}
          >
            Accept invitation
          </Button>
          <Button
            className="w-full"
            variant="outline"
            onClick={onDecline}
            loading={isDeclining}
            disabled={isBusy}
          >
            Decline
          </Button>
        </div>
        <SignedInAs email={userEmail} onSwitchAccount={onSwitchAccount} />
      </div>
    </AuthCard>
  );
}
