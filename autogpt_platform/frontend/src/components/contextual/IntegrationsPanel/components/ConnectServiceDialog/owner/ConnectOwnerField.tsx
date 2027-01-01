"use client";

import { useId } from "react";

import { Avatar, AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Button } from "@/components/atoms/Button/Button";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import { formatTeamSize } from "@/components/molecules/TeamRow/helpers";
import { TeamChoice } from "@/components/molecules/TeamRow/TeamChoice";
import { NamedRow, TeamRow } from "@/components/molecules/TeamRow/TeamRow";
import { useAuth } from "@/lib/auth/hooks/useAuth";

import { JUST_YOU, useConnectOwner } from "./ConnectOwner";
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
            {teams.map((team) => {
              const row = {
                id: team.id,
                name: team.name,
                isDefault: team.is_default,
                joinPolicy: team.join_policy,
                memberCount: team.member_count,
              };
              return (
                <TeamChoice
                  key={team.id}
                  isDrawer
                  isDisabled={isSettled}
                  isSelected={owner.id === team.id}
                  onSelect={() =>
                    setOwner({
                      kind: "team",
                      id: team.id,
                      name: team.name,
                      memberCount: team.member_count,
                    })
                  }
                >
                  <TeamRow
                    team={row}
                    detail={`${formatTeamSize(row, orgName)}. Everyone in it can use it, and the experts you choose.`}
                  />
                </TeamChoice>
              );
            })}
            {org ? (
              <TeamChoice
                isDrawer
                isDisabled={isSettled}
                isSelected={owner.kind === "organization"}
                onSelect={() =>
                  setOwner({
                    kind: "organization",
                    id: org.id,
                    name: org.name,
                    memberCount: org.memberCount,
                  })
                }
              >
                <NamedRow
                  mark={<OrgTile name={org.name} avatarUrl={org.avatarUrl} />}
                  name={org.name}
                  detail={whoInOrgCanUseIt(org)}
                />
              </TeamChoice>
            ) : null}
          </div>
        </div>
      ) : (
        <div className="flex items-center gap-3 rounded-xl border border-border-base px-3 py-2">
          {owner.kind === "organization" ? (
            <OrgTile name={owner.name} avatarUrl={org?.avatarUrl} />
          ) : (
            <TeamTile teamId={owner.id} name={owner.name} isDefault={false} />
          )}
          <Text variant="body" weight="medium" className="min-w-0 flex-1">
            For {owner.name}
          </Text>
          <Button
            type="button"
            variant="link"
            size="inline"
            disabled={isSettled}
            onClick={() => setIsAsking(true)}
          >
            Change
          </Button>
        </div>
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
