import { Copy01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { InvitedBy } from "@/components/contextual/InvitationSheet/components/InvitedBy";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useToast } from "@/components/molecules/Toast/use-toast";
import {
  formatInvitationDay,
  INVITATIONS_STAY_OPEN,
} from "@/services/org-team/invitation-words";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";

import { askForNewInvitation, theSender } from "../copy";
import { InviteCard, InviteHeading } from "./InviteCard";
import { SignedInAs } from "./SignedInAs";

interface Props {
  details: InvitationDetailsResponse;
  userEmail: string | null;
  onSwitchAccount: () => void;
}

export function EndedView({ details, userEmail, onSwitchAccount }: Props) {
  const { toast } = useToast();
  const [isCopied, setIsCopied] = useState(false);
  const message = askForNewInvitation(details);
  const lastDay = details.expires_at
    ? ` on ${formatInvitationDay(details.expires_at)}`
    : "";

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(message);
      setIsCopied(true);
    } catch {
      toast({
        title: "Couldn't copy the message",
        description: "Select the text and copy it yourself.",
        variant: "destructive",
      });
    }
  }

  return (
    <InviteCard>
      <InvitedBy
        orgName={details.org_name}
        sender={details.invited_by}
        line={`invited you to ${details.org_name}`}
        labelWithoutSender="An invitation to join"
      />
      <InviteHeading title={`This invitation ended${lastDay}`}>
        {INVITATIONS_STAY_OPEN} Ask {theSender(details)} to send a new one.
      </InviteHeading>
      <div className="flex flex-col gap-3 rounded-lg bg-surface-muted p-4">
        <Text variant="body" className="break-words">
          {message}
        </Text>
        <div>
          <Button
            variant="secondary"
            size="small"
            leadingIcon={isCopied ? Tick02Icon : Copy01Icon}
            onClick={handleCopy}
          >
            {isCopied ? "Copied" : "Copy the message"}
          </Button>
        </div>
      </div>
      <div>
        <Button as="NextLink" href={HOME_PATH} variant="secondary">
          Go to AutoGPT
        </Button>
      </div>
      <SignedInAs email={userEmail} onSwitchAccount={onSwitchAccount} />
    </InviteCard>
  );
}
