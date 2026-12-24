"use client";

import { Cancel01Icon, Copy01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import type { SentInvitation } from "../../helpers";
import { copyInvitationLink } from "./helpers";

interface Props {
  invitation: SentInvitation;
  onDismiss: () => void;
}

export function InvitationLinkNotice({ invitation, onDismiss }: Props) {
  return (
    <div
      className="flex max-w-xl flex-col gap-2 rounded-xl border border-border-base bg-surface-muted p-4"
      data-testid="org-invitation-link"
    >
      <div className="flex items-start justify-between gap-3">
        <Text variant="body" weight="medium">
          {invitation.emailSent
            ? `Invitation link for ${invitation.email}`
            : `Send this link to ${invitation.email}`}
        </Text>
        <Button
          variant="icon"
          size="icon-xs"
          leadingIcon={Cancel01Icon}
          aria-label="Hide the invitation link"
          onClick={onDismiss}
        />
      </div>
      <div className="flex items-center gap-2 rounded-md border border-border-base bg-surface p-3">
        {/* ph-no-capture keeps the link's token out of session replays. */}
        <div className="ph-no-capture min-w-0 flex-1">
          <Text
            as="code"
            variant="small"
            tone="emphasis"
            mono
            className="break-all"
          >
            {invitation.link}
          </Text>
        </div>
        <Button
          variant="secondary"
          size="small"
          leadingIcon={Copy01Icon}
          aria-label="Copy invitation link"
          onClick={() => copyInvitationLink(invitation.link)}
        >
          Copy
        </Button>
      </div>
      <Text variant="small" tone="muted">
        Only {invitation.email} can accept it, until{" "}
        {invitation.expiresAt.toLocaleDateString()}. Resending the invitation
        makes a new link and retires this one.
      </Text>
    </div>
  );
}
