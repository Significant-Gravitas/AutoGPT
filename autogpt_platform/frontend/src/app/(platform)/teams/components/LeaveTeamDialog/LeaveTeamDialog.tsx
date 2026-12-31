"use client";

import { useState } from "react";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { isLongTeamName, teamInSentence } from "../../helpers";
import { useLeaveState } from "../../useLeaveState";
import { LeaveQuestion } from "./components/LeaveQuestion";
import { NextTeamAdmin } from "./components/NextTeamAdmin";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  onClose: () => void;
  onLeft?: () => void;
}

/** Leaving a team: what it deletes, line by line. A team's only team admin
 *  picks the next one first. Mounted while it is open. */
export function LeaveTeamDialog({
  orgID,
  orgName,
  team,
  onClose,
  onLeft,
}: Props) {
  const { state, members, isAlone } = useLeaveState({ orgID, team });
  const [isBusy, setIsBusy] = useState(false);
  const teamName = teamInSentence(team.name);
  const stay = isLongTeamName(team.name)
    ? "Stay in the team"
    : `Stay in ${team.name}`;

  return (
    <Dialog
      title={
        state === "only-admin"
          ? `Who is ${teamName}'s next team admin?`
          : `Leave ${teamName}?`
      }
      styling={{ maxWidth: "30rem" }}
      forceOpen={isBusy}
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open) onClose();
        },
      }}
    >
      <Dialog.Content>
        {state === "loading" ? (
          <Skeleton className="h-48 w-full" />
        ) : state === "only-one" ? (
          <div className="flex flex-col gap-5">
            <Text variant="body" tone="secondary">
              You&apos;re the only one in {teamName}, so you can&apos;t leave
              yet. Add someone and make them a team admin first.
            </Text>
            <Button
              variant="secondary"
              size="small"
              className="lg:self-end"
              onClick={onClose}
            >
              {stay}
            </Button>
          </div>
        ) : state === "only-admin" ? (
          <NextTeamAdmin
            orgID={orgID}
            orgName={orgName}
            team={team}
            members={members}
            stay={stay}
            onStay={onClose}
            onBusy={setIsBusy}
          />
        ) : (
          <LeaveQuestion
            orgID={orgID}
            team={team}
            orgName={orgName}
            isAlone={isAlone}
            stay={stay}
            onStay={onClose}
            onBusy={setIsBusy}
            onLeft={() => {
              onClose();
              onLeft?.();
            }}
          />
        )}
      </Dialog.Content>
    </Dialog>
  );
}
