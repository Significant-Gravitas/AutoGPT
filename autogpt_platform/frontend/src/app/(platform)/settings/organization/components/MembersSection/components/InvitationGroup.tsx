"use client";

import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";

import { GroupHeading } from "./GroupHeading";
import { InvitationRow } from "./InvitationRow";

const FIRST_SHOWN = 5;

interface Props {
  title: string;
  invitations: InvitationResponse[];
  teams: TeamResponse[];
  showAll: boolean;
  onOpen: (invitation: InvitationResponse) => void;
}

export function InvitationGroup({
  title,
  invitations,
  teams,
  showAll,
  onOpen,
}: Props) {
  const [isExpanded, setIsExpanded] = useState(false);
  const shown =
    isExpanded || showAll ? invitations : invitations.slice(0, FIRST_SHOWN);

  if (invitations.length === 0) return null;

  return (
    <div className="flex flex-col gap-1">
      <GroupHeading title={title} />
      <ul
        aria-label={title}
        className="flex flex-col divide-y divide-separator"
      >
        {shown.map((invitation) => (
          <InvitationRow
            key={invitation.id}
            invitation={invitation}
            teams={teams}
            onOpen={() => onOpen(invitation)}
          />
        ))}
      </ul>
      {shown.length < invitations.length ? (
        <div className="border-t border-separator pt-3">
          <Button
            variant="link-quiet"
            size="inline"
            tone="secondary"
            rightIcon={<Icon icon={ArrowDown01Icon} size={16} />}
            onClick={() => setIsExpanded(true)}
          >
            Show all {invitations.length} invitations
          </Button>
        </div>
      ) : null}
    </div>
  );
}
