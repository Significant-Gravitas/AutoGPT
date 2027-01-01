"use client";

import type { TeamToJoin } from "@/app/api/__generated__/models/teamToJoin";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { PlainNote } from "../PlainNote";
import { useJoinTeamToShare } from "./useJoinTeamToShare";

interface Props {
  orgId: string;
  team: TeamToJoin;
  /** Whether a team has it, whose access they can still stop. */
  hasShares: boolean;
  onJoined: () => Promise<void>;
}

export function JoinTeamToShare({ orgId, team, hasShares, onJoined }: Props) {
  const { isJoining, handleJoin } = useJoinTeamToShare({
    orgId,
    team,
    onJoined,
  });
  const canStillStop = hasShares
    ? " You can still stop sharing with the teams above."
    : "";

  if (!team.can_join) {
    return (
      <PlainNote>
        {team.name} is private, so one of its team admins needs to add you.
        {canStillStop}
      </PlainNote>
    );
  }
  return (
    <div className="flex flex-col gap-3 rounded-2xl border border-border-base p-3 md:flex-row md:items-center">
      <div className="min-w-0 flex-1">
        <Text variant="body" weight="medium" className="break-words">
          Join {team.name} to share its workflows
        </Text>
        <Text variant="small" tone="muted" className="break-words">
          It is {team.name}&apos;s workflow.{canStillStop}
        </Text>
      </div>
      <Button
        size="small"
        loading={isJoining}
        onClick={handleJoin}
        className="shrink-0 max-md:w-full"
      >
        Join {team.name}
      </Button>
    </div>
  );
}
