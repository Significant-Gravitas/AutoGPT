"use client";

import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { EnvelopeCircle } from "./EnvelopeCircle";
import { GroupHeading } from "./GroupHeading";
import { InvitationRow } from "./InvitationRow";

const FIRST_SHOWN = 5;

interface Props {
  waiting: InvitationResponse[];
  expired: InvitationResponse[];
  teams: TeamResponse[];
  hasFailed: boolean;
  isRetrying: boolean;
  onRetry: () => void;
  // A search looks through every invitation, so none is held back.
  showAll: boolean;
}

export function InvitationGroups({
  waiting,
  expired,
  teams,
  hasFailed,
  isRetrying,
  onRetry,
  showAll,
}: Props) {
  const [isExpanded, setIsExpanded] = useState(false);
  const shown = isExpanded || showAll ? waiting : waiting.slice(0, FIRST_SHOWN);

  if (hasFailed)
    return (
      <div className="flex flex-col gap-1">
        <GroupHeading title="Invited" />
        <div className="flex items-center gap-3 py-2">
          <EnvelopeCircle />
          <Text variant="body" tone="secondary" className="flex-1">
            Couldn&apos;t load invitations.
          </Text>
          <Button
            variant="link"
            size="inline"
            loading={isRetrying}
            onClick={onRetry}
          >
            Try again
          </Button>
        </div>
      </div>
    );

  return (
    <>
      {waiting.length > 0 ? (
        <div className="flex flex-col gap-1">
          <GroupHeading title="Invited" />
          <ul
            aria-label="Invited"
            className="flex flex-col divide-y divide-separator"
          >
            {shown.map((invitation) => (
              <InvitationRow
                key={invitation.id}
                invitation={invitation}
                teams={teams}
              />
            ))}
          </ul>
          {shown.length < waiting.length ? (
            <div className="border-t border-separator pt-3">
              <Button
                variant="link-quiet"
                size="inline"
                tone="secondary"
                rightIcon={<Icon icon={ArrowDown01Icon} size={16} />}
                onClick={() => setIsExpanded(true)}
              >
                Show all {waiting.length} invitations
              </Button>
            </div>
          ) : null}
        </div>
      ) : null}
      {expired.length > 0 ? (
        <div className="flex flex-col gap-1">
          <GroupHeading title="Expired" />
          <ul
            aria-label="Expired"
            className="flex flex-col divide-y divide-separator"
          >
            {expired.map((invitation) => (
              <InvitationRow
                key={invitation.id}
                invitation={invitation}
                teams={teams}
              />
            ))}
          </ul>
        </div>
      ) : null}
    </>
  );
}
