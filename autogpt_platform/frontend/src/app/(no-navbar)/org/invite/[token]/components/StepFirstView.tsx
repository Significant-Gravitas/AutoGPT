import { Mail01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { InvitedBy } from "@/components/contextual/InvitationSheet/components/InvitedBy";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useSendVerificationEmail } from "@/components/auth/useSendVerificationEmail";
import { invitedRole } from "@/services/org-team/invitation-words";

import { theSender, whyConfirm } from "../copy";
import { Address } from "./Address";
import { InviteCard, InviteHeading } from "./InviteCard";
import { SignedInAs } from "./SignedInAs";

interface Props {
  details: InvitationDetailsResponse;
  userEmail: string | null;
  invitePath: string;
  isChecking: boolean;
  /** They say the address is confirmed, perhaps on another device. */
  onCheck: () => void;
  onNotNow: () => void;
  onSwitchAccount: () => void;
}

/** Someone invited with a role confirms their address before they can join. */
export function StepFirstView({
  details,
  userEmail,
  invitePath,
  isChecking,
  onCheck,
  onNotNow,
  onSwitchAccount,
}: Props) {
  const { email, org_name } = details;
  const [isSent, setIsSent] = useState(false);
  const { cooldown, isSending, canSend, send } = useSendVerificationEmail({
    email,
    next: invitePath,
  });

  async function handleSend() {
    if (await send()) setIsSent(true);
  }

  return (
    <InviteCard>
      <InvitedBy
        orgName={details.org_name}
        sender={details.invited_by}
        line={`invited you as ${invitedRole(details)}`}
      />
      <div aria-live="polite">
        {isSent ? (
          <InviteHeading
            title={
              <>
                Check <Address isInHeading>{email}</Address>
              </>
            }
          >
            Open the link we sent and you&apos;ll come back here, ready to join{" "}
            {org_name}. If it asks for a new password, set one and sign in with
            it.
          </InviteHeading>
        ) : (
          <InviteHeading title={`One step before you join ${org_name}`}>
            {whyConfirm(details, email)}
          </InviteHeading>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          variant={isSent ? "secondary" : "primary"}
          leadingIcon={isSent ? undefined : Mail01Icon}
          loading={isSending}
          disabled={!canSend}
          onClick={handleSend}
        >
          {cooldown > 0
            ? `Resend email in ${cooldown}s`
            : isSent
              ? "Resend email"
              : "Email me a link"}
        </Button>
        <Button variant="secondary" onClick={onNotNow}>
          Not now
        </Button>
      </div>
      {isSent ? (
        <div>
          <Button
            variant="link-quiet"
            size="inline-xs"
            tone="secondary"
            disabled={isChecking}
            onClick={onCheck}
          >
            I&apos;ve confirmed my address
          </Button>
        </div>
      ) : (
        <Text variant="small" tone="muted">
          Open the link and you&apos;ll come back here, ready to join.
          Can&apos;t get email there? Ask {theSender(details)} to invite you as
          a member and make you {invitedRole(details)} after.
        </Text>
      )}
      <SignedInAs email={userEmail} onSwitchAccount={onSwitchAccount} />
    </InviteCard>
  );
}
