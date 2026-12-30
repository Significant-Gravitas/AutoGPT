"use client";

import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import {
  MAX_TEAM_NAME_LENGTH,
  MAX_TEAM_PURPOSE_LENGTH,
  NO_PLACEHOLDER,
  teamInSentence,
} from "../../helpers";
import { JoinPolicyChoice } from "../JoinPolicyChoice/JoinPolicyChoice";
import { PeopleTickList } from "../PeopleTickList/PeopleTickList";
import { useNewTeam } from "./useNewTeam";

interface Props {
  orgID: string;
  orgName: string;
  // The name the first step opens with.
  startingName?: string;
  onClose: () => void;
}

/** A new team in two steps: what it is, then who is in it. Opens the team's
 *  members once it is made. Mounted while it is open. */
export function NewTeamDialog({
  orgID,
  orgName,
  startingName = "",
  onClose,
}: Props) {
  const {
    step,
    goToPeople,
    goBack,
    name,
    setName,
    teamName,
    nameError,
    canGoOn,
    purpose,
    setPurpose,
    joinPolicy,
    setJoinPolicy,
    people,
    isLoadingPeople,
    isPeopleError,
    refetchPeople,
    ticked,
    setTicked,
    isCreating,
    create,
  } = useNewTeam({ orgID, startingName, onClose });

  return (
    <Dialog
      title={
        step === "team" ? "New team" : `Who is in ${teamInSentence(teamName)}?`
      }
      variant="compact"
      styling={{ maxWidth: "28rem" }}
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open && !isCreating) onClose();
        },
      }}
    >
      <Dialog.Content>
        {step === "team" ? (
          <form
            className="flex flex-col gap-4"
            onSubmit={(event) => {
              event.preventDefault();
              if (canGoOn) goToPeople();
            }}
          >
            <Input
              id="new-team-name"
              label="Name"
              size="small"
              textSize="body-lg"
              placeholder={NO_PLACEHOLDER}
              value={name}
              onChange={(event) => setName(event.target.value)}
              maxLength={MAX_TEAM_NAME_LENGTH}
              error={nameError ?? undefined}
              wrapperClassName={nameError ? "!mb-3" : "!mb-0"}
            />
            <Input
              id="new-team-purpose"
              label="What is it for?"
              hint="One line. It shows under the team's name."
              size="small"
              textSize="body-lg"
              placeholder={NO_PLACEHOLDER}
              value={purpose}
              onChange={(event) => setPurpose(event.target.value)}
              maxLength={MAX_TEAM_PURPOSE_LENGTH}
              wrapperClassName="!mb-0"
            />
            <JoinPolicyChoice
              orgName={orgName}
              value={joinPolicy}
              onChange={setJoinPolicy}
            />
            <Foot step="Step 1 of 2">
              <Button
                type="button"
                variant="secondary"
                size="small"
                onClick={onClose}
              >
                Cancel
              </Button>
              <Button
                type="submit"
                size="small"
                disabled={!canGoOn}
                rightIcon={<Icon icon={ArrowRight01Icon} size={14} />}
              >
                Next: who&apos;s in it
              </Button>
            </Foot>
          </form>
        ) : (
          <div className="flex flex-col gap-3">
            {isPeopleError ? (
              <ErrorCard
                context="members"
                responseError={{
                  message: `We couldn't load ${orgName}'s members.`,
                }}
                onRetry={() => void refetchPeople()}
              />
            ) : isLoadingPeople ? (
              <Skeleton className="h-48 w-full" />
            ) : people.length ? (
              <PeopleTickList
                orgName={orgName}
                people={people}
                ticked={ticked}
                onChange={setTicked}
                disabled={isCreating}
              />
            ) : (
              <div className="flex flex-col gap-1 rounded-lg border border-dashed border-border-strong p-4">
                <Text variant="body" weight="medium">
                  Nobody else is at {orgName} yet
                </Text>
                <Text variant="small" tone="secondary">
                  Invite people from Members. Then add them from{" "}
                  {teamInSentence(teamName)}&apos;s own page.
                </Text>
              </div>
            )}
            <Text variant="small" tone="secondary">
              {people.length
                ? "You're in it too, as its team admin."
                : "You're in it, as its team admin."}
            </Text>
            <Foot step="Step 2 of 2">
              <Button
                variant="secondary"
                size="small"
                disabled={isCreating}
                onClick={goBack}
              >
                Back
              </Button>
              <Button
                size="small"
                loading={isCreating}
                onClick={() => void create()}
              >
                {isCreating
                  ? "Creating…"
                  : ticked.length
                    ? `Create team with ${ticked.length + 1} members`
                    : "Create team"}
              </Button>
            </Foot>
          </div>
        )}
      </Dialog.Content>
    </Dialog>
  );
}

function Foot({ step, children }: { step: string; children: ReactNode }) {
  return (
    <div className="flex items-center gap-3 pt-3">
      <Text variant="small" tone="muted" className="flex-1 max-lg:hidden">
        {step}
      </Text>
      <div className="flex flex-1 flex-col-reverse gap-2 lg:flex-none lg:flex-row">
        {children}
      </div>
    </div>
  );
}
