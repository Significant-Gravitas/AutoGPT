"use client";

import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { VerifyEmailAction } from "@/components/auth/VerifyEmailAction/VerifyEmailAction";
import { needsVerifiedEmail } from "@/services/org-team/invitation-refusal";
import { formatOpenUntil } from "@/services/org-team/invitation-words";

import { useMyInvitationsSection } from "./useMyInvitationsSection";

export function MyInvitationsSection() {
  const {
    invitations,
    userEmail,
    answeringId,
    refusals,
    handleAccept,
    handleDecline,
  } = useMyInvitationsSection();

  if (invitations.length === 0) {
    return null;
  }

  return (
    <section
      className="flex flex-col gap-3 rounded-xl border border-brand/20 bg-accent-surface p-4"
      data-testid="my-invitations-section"
    >
      <Text variant="h4" as="h2">
        You&apos;ve been invited
      </Text>
      <Text variant="body">
        Accept to join the organization, or decline the invitation.
      </Text>
      <ul className="flex flex-col gap-3">
        {invitations.map((invitation) => (
          <li
            key={invitation.id}
            className="flex flex-col gap-1"
            data-testid="my-invitation-row"
          >
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex min-w-0 flex-1 flex-col">
                <span className="truncate text-body font-medium">
                  {invitation.org_name}
                </span>
                <span className="text-caption text-foreground-tertiary">
                  Open until {formatOpenUntil(invitation.expires_at)}
                </span>
              </div>
              {invitation.is_admin ? <Badge variant="info">Admin</Badge> : null}
              <Button
                size="small"
                loading={answeringId === invitation.id}
                disabled={answeringId !== null}
                aria-label={`Accept the invitation to ${invitation.org_name}`}
                onClick={() => handleAccept(invitation)}
              >
                Accept
              </Button>
              <Button
                size="small"
                variant="ghost"
                disabled={answeringId !== null}
                aria-label={`Decline the invitation to ${invitation.org_name}`}
                onClick={() => handleDecline(invitation)}
              >
                Decline
              </Button>
            </div>
            {refusals[invitation.id] ? (
              <Text variant="small" tone="danger" role="alert">
                {refusals[invitation.id]}
              </Text>
            ) : null}
            {userEmail && needsVerifiedEmail(refusals[invitation.id]) ? (
              <VerifyEmailAction
                email={userEmail}
                next="/settings/organization"
              />
            ) : null}
          </li>
        ))}
      </ul>
    </section>
  );
}
