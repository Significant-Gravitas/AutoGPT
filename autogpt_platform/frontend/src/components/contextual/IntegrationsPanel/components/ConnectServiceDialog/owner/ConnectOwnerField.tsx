"use client";

import { useId } from "react";

import { Avatar, AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Text } from "@/components/atoms/Text/Text";
import { TeamChoice } from "@/components/molecules/TeamRow/TeamChoice";
import { NamedRow } from "@/components/molecules/TeamRow/TeamRow";
import { useAuth } from "@/lib/auth/hooks/useAuth";

import { ChosenOwner } from "./ChosenOwner";
import { JUST_YOU, useConnectOwner } from "./ConnectOwner";
import { OnlyYours } from "./OnlyYours";
import { OwnerChoices } from "./OwnerChoices";
import { whatItAsks, whatItMeans, whoInOrgCanUseIt } from "./helpers";

interface Props {
  isSignIn: boolean;
  /** The service that is signed in to, to say what it is going to ask for. */
  provider?: string;
}

/** "Which team?", above the button of a form that connects a service. Nothing
 *  where it isn't asked. */
export function ConnectOwnerField({ isSignIn, provider }: Props) {
  const choice = useConnectOwner();
  const headingID = useId();
  const { user } = useAuth();
  if (!choice) return null;
  const {
    owner,
    setOwner,
    isAsking,
    setIsAsking,
    isSettled,
    teams,
    org,
    orgName,
  } = choice;
  // Somebody who can connect for nobody else isn't asked.
  if (teams.length === 0 && !org && owner.kind === "you")
    return choice.isLoading ? null : (
      <OnlyYours orgID={choice.orgID} teams={choice.others} />
    );
  const meaning = whatItMeans(owner, isSignIn, user?.email);
  const asks = provider ? whatItAsks(choice.askOf(provider), owner) : null;

  return (
    <div className="flex flex-col gap-3">
      {isAsking ? (
        <div className="flex flex-col gap-2">
          <Text id={headingID} variant="body" weight="medium">
            Which team?
          </Text>
          <div
            role="radiogroup"
            aria-labelledby={headingID}
            className="flex flex-col gap-1 rounded-xl border border-border-base p-1"
          >
            {choice.isForOthers ? null : (
              <TeamChoice
                isDrawer
                isDisabled={isSettled}
                isSelected={owner.kind === "you"}
                onSelect={() => setOwner(JUST_YOU)}
              >
                <NamedRow
                  mark={
                    <Avatar className="size-6">
                      <AvatarFallback size={24}>
                        {user?.email ?? "You"}
                      </AvatarFallback>
                    </Avatar>
                  }
                  name="Just you"
                  detail="Only you, your own experts and your own runs."
                />
              </TeamChoice>
            )}
            <OwnerChoices
              teams={teams}
              org={org}
              orgName={orgName}
              chosenID={owner.id}
              isDisabled={isSettled}
              onChoose={setOwner}
              describeTeam={(size) =>
                `${size}. Everyone in it can use it, and the experts you choose.`
              }
              orgDetail={org ? whoInOrgCanUseIt(org) : ""}
            />
          </div>
        </div>
      ) : (
        <ChosenOwner
          owner={owner}
          orgAvatarUrl={org?.avatarUrl}
          isDisabled={isSettled}
          onChange={() => setIsAsking(true)}
        />
      )}
      {meaning ? (
        <div className="flex flex-col gap-2 rounded-xl bg-surface-muted p-3">
          <Text variant="small" tone="secondary">
            {meaning}
          </Text>
          {asks ? (
            <Text variant="small" tone="secondary">
              {asks}
            </Text>
          ) : null}
        </div>
      ) : null}
      {meaning && !isSignIn ? (
        <Text variant="small" tone="muted">
          Nobody can read the key once it is saved.
        </Text>
      ) : null}
    </div>
  );
}
