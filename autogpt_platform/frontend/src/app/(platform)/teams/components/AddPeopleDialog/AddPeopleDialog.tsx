"use client";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { isLongTeamName, teamInSentence } from "../../helpers";
import { PeopleTickList } from "../PeopleTickList/PeopleTickList";
import { useAddPeople } from "./useAddPeople";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  onClose: () => void;
}

/** Ticks people of the organization and adds them all at once. Mounted while
 *  it is open. */
export function AddPeopleDialog({ orgID, orgName, team, onClose }: Props) {
  const {
    people,
    ticked,
    setTicked,
    failed,
    problem,
    isAdding,
    handleAdd,
    isLoading,
    isError,
    refetch,
  } = useAddPeople({ orgID, team, onClose });
  const isLong = isLongTeamName(team.name);
  const teamName = teamInSentence(team.name);
  const count = ticked.length;
  // With anyone else ticked, or not all of them, it is adding people again.
  const isRetry =
    problem !== null &&
    count === failed.length &&
    failed.every((id) => ticked.includes(id));

  return (
    <Dialog
      title={isLong ? "Add people" : `Add people to ${team.name}`}
      variant="compact"
      styling={{ maxWidth: "28rem" }}
      forceOpen={isAdding}
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open) onClose();
        },
      }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-3">
          {isLong ? (
            <Text variant="small" tone="secondary" className="break-words">
              To {team.name}
            </Text>
          ) : null}
          {isError ? (
            <ErrorCard
              context="members"
              responseError={{
                message: `We couldn't load ${team.name}'s members.`,
              }}
              onRetry={refetch}
            />
          ) : isLoading ? (
            <Skeleton className="h-48 w-full" />
          ) : people.length ? (
            <>
              <PeopleTickList
                orgName={orgName}
                people={people}
                ticked={ticked}
                onChange={setTicked}
                failed={failed}
                disabled={isAdding}
              />
              {problem ? (
                <Alert variant="error">
                  <AlertDescription>{problem}</AlertDescription>
                </Alert>
              ) : (
                <Text variant="small" tone="secondary">
                  They can use {teamName}&apos;s workflows straight away. Nobody
                  gets an email. Someone who isn&apos;t at {orgName} yet needs
                  an invitation first.
                </Text>
              )}
            </>
          ) : (
            <Text variant="body" tone="secondary">
              {/* Who looks after a team from outside isn't in it. */}
              {team.is_member ? "Everyone" : "Everyone else"} at {orgName} is
              already in {teamName}.
            </Text>
          )}
          <div className="flex flex-col-reverse gap-2 pt-3 lg:flex-row lg:justify-end">
            <Button
              variant="secondary"
              size="small"
              disabled={isAdding}
              onClick={onClose}
            >
              {problem || !people.length ? "Close" : "Cancel"}
            </Button>
            {people.length ? (
              <Button
                size="small"
                disabled={!count}
                loading={isAdding}
                onClick={() => void handleAdd()}
              >
                {isRetry
                  ? "Try again"
                  : count === 0
                    ? "Add people"
                    : count === 1
                      ? "Add 1 person"
                      : `Add ${count} people`}
              </Button>
            ) : null}
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
