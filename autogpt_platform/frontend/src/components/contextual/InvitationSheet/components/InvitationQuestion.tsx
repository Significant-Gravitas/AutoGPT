import { useEffect, useRef } from "react";

import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { Button } from "@/components/atoms/Button/Button";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { Text } from "@/components/atoms/Text/Text";
import {
  buttonWithName,
  formatInvitationDay,
  invitedRole,
  joiningMeans,
} from "@/services/org-team/invitation-words";

interface Props {
  invitation: UserInvitationResponse;
  refusal: string | null;
  isDeclining: boolean;
  isJoining: boolean;
  isSendingDecline: boolean;
  onJoin: () => void;
  onNotNow: () => void;
  onAskToDecline: () => void;
  onDecline: () => void;
  onKeep: () => void;
}

export function InvitationQuestion({
  invitation,
  refusal,
  isDeclining,
  isJoining,
  isSendingDecline,
  onJoin,
  onNotNow,
  onAskToDecline,
  onDecline,
  onKeep,
}: Props) {
  const { org_name } = invitation;
  const declineRef = useRef<HTMLDivElement>(null);
  const wasDeclining = useRef(false);

  // "Keep it" goes with the confirmation, so the focus returns to where that
  // was opened from.
  useEffect(() => {
    if (wasDeclining.current && !isDeclining) {
      declineRef.current?.querySelector("button")?.focus();
    }
    wasDeclining.current = isDeclining;
  }, [isDeclining]);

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
      {isDeclining ? (
        <DeclineConfirm
          isSending={isSendingDecline}
          onDecline={onDecline}
          onKeep={onKeep}
        />
      ) : (
        <>
          {refusal ? (
            <Text variant="small" tone="secondary" role="alert">
              {refusal}
            </Text>
          ) : null}
          <div className="flex flex-col gap-2 md:flex-row">
            <Button
              className="max-md:w-full"
              loading={isJoining}
              onClick={onJoin}
            >
              {isJoining ? "Joining…" : buttonWithName("Join", org_name)}
            </Button>
            <Button
              variant="secondary"
              className="max-md:w-full"
              disabled={isJoining}
              onClick={onNotNow}
            >
              Not now
            </Button>
          </div>
          <div
            ref={declineRef}
            className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1"
          >
            <Text variant="small" tone="muted">
              Open until {formatInvitationDay(invitation.expires_at)}.
            </Text>
            <Button
              variant="link-quiet"
              size="inline-xs"
              tone="secondary"
              disabled={isJoining}
              onClick={onAskToDecline}
            >
              Decline instead
            </Button>
          </div>
        </>
      )}
    </div>
  );
}

interface DeclineConfirmProps {
  isSending: boolean;
  onDecline: () => void;
  onKeep: () => void;
}

function DeclineConfirm({ isSending, onDecline, onKeep }: DeclineConfirmProps) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    ref.current?.focus();
  }, []);

  return (
    <div
      ref={ref}
      role="group"
      aria-label="Decline this invitation? To join later you would need a new one."
      tabIndex={-1}
      className="flex flex-col gap-3 rounded-lg bg-surface-muted p-4 outline-none"
    >
      <Text variant="body">
        Decline this invitation? To join later you would need a new one.
      </Text>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          variant="secondary"
          size="small"
          loading={isSending}
          onClick={onDecline}
        >
          Decline
        </Button>
        <Button
          variant="ghost"
          size="small"
          tone="secondary"
          disabled={isSending}
          onClick={onKeep}
        >
          Keep it
        </Button>
      </div>
    </div>
  );
}
