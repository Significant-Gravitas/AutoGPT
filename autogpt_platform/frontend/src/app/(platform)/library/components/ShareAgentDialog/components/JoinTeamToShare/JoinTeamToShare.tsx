"use client";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { useJoinTeamToShare } from "./useJoinTeamToShare";

interface Props {
  orgId: string | null;
  team: TeamResponse;
  onJoined: () => Promise<void>;
}

export function JoinTeamToShare({ orgId, team, onJoined }: Props) {
  const { canJoin, isJoining, handleJoin } = useJoinTeamToShare({
    orgId,
    team,
    onJoined,
  });

  return (
    <div className="flex flex-col gap-2" data-testid="share-join-first">
      <Text variant="body" weight="medium">
        Join {team.name} to share its workflows.
      </Text>
      <Text variant="small" tone="muted">
        {canJoin
          ? "You can still see who this workflow is shared with, and stop sharing it."
          : `${team.name} is private, so one of its admins needs to add you. You can still see who this workflow is shared with, and stop sharing it.`}
      </Text>
      {canJoin ? (
        <div className="flex justify-end">
          <Button
            variant="secondary"
            size="small"
            loading={isJoining}
            onClick={handleJoin}
          >
            Join {team.name}
          </Button>
        </div>
      ) : null}
    </div>
  );
}
