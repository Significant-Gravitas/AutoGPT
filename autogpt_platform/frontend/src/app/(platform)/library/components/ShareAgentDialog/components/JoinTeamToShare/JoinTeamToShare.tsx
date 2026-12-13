"use client";

import type { TeamToJoin } from "@/app/api/__generated__/models/teamToJoin";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { useJoinTeamToShare } from "./useJoinTeamToShare";

interface Props {
  orgId: string | null;
  team: TeamToJoin;
  onJoined: () => Promise<void>;
}

export function JoinTeamToShare({ orgId, team, onJoined }: Props) {
  const { isJoining, handleJoin } = useJoinTeamToShare({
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
        {team.can_join
          ? "You can still see which teams this workflow is shared with, and revoke their access."
          : `${team.name} is private, so one of its admins needs to add you. You can still see which teams this workflow is shared with, and revoke their access.`}
      </Text>
      {team.can_join ? (
        <div className="flex justify-end">
          <Button
            variant="secondary"
            size="small"
            loading={isJoining}
            disabled={!orgId}
            onClick={handleJoin}
          >
            Join {team.name}
          </Button>
        </div>
      ) : null}
    </div>
  );
}
