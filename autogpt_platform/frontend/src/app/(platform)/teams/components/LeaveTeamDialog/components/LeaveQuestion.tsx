"use client";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

import { teamAtStart, teamInSentence } from "../../../helpers";
import { FateList } from "../../FateList/FateList";
import { fatesOfLeaving } from "../../FateList/fates";
import { useLeaveQuestion } from "./useLeaveQuestion";

interface Props {
  orgID: string;
  team: TeamResponse;
  orgName: string;
  isAlone: boolean;
  // The button that closes the dialog.
  stay: string;
  onStay: () => void;
  onBusy: (isBusy: boolean) => void;
  onLeft: () => void;
}

/** What leaving deletes and what the team keeps, then leaving. */
export function LeaveQuestion({
  orgID,
  team,
  orgName,
  isAlone,
  stay,
  onStay,
  onBusy,
  onLeft,
}: Props) {
  const {
    chats,
    files,
    experts,
    mayHaveKeys,
    losesOwnWorkflows,
    heir,
    isLoading,
    isLeaving,
    leave,
  } = useLeaveQuestion({ orgID, team, isAlone, onBusy, onLeft });
  const teamName = teamInSentence(team.name);

  return (
    <>
      <Text variant="body" tone="secondary">
        Here is what happens to what you have in {teamName}.
      </Text>
      {isLoading ? (
        <Skeleton className="my-3 h-96 w-full" />
      ) : (
        <FateList
          fates={fatesOfLeaving({
            teamID: team.id,
            teamName,
            chats,
            files,
            experts,
            mayHaveKeys,
            orgName,
            losesOwnWorkflows,
            heir,
          })}
        />
      )}
      <Text variant="small" tone="muted">
        {teamAtStart(team.name)}{" "}
        {team.join_policy === "OPEN"
          ? "is open, so you can join again."
          : "is private, so a team admin would have to add you again."}{" "}
        What&apos;s deleted doesn&apos;t come back.
      </Text>
      <div className="flex flex-col-reverse gap-2 pt-5 lg:flex-row lg:justify-end lg:gap-3">
        <Button
          variant="secondary"
          size="small"
          disabled={isLeaving}
          onClick={onStay}
        >
          {stay}
        </Button>
        <Button
          variant="destructive"
          size="small"
          loading={isLeaving}
          disabled={isLoading}
          onClick={() => void leave()}
        >
          Leave and delete these
        </Button>
      </div>
    </>
  );
}
