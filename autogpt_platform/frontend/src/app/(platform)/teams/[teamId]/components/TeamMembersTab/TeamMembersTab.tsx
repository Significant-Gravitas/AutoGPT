"use client";

import { Mail01Icon, UserAdd01Icon } from "@hugeicons/core-free-icons";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";

import { teamInSentence } from "../../../helpers";
import { countMembers } from "../../helpers";
import { GeneralMembers } from "./components/GeneralMembers";
import { MemberRow } from "./components/MemberRow";
import { NotAddedStrip } from "./components/NotAddedStrip/NotAddedStrip";
import { PersonPanel } from "./components/PersonPanel/PersonPanel";
import { RemovePersonDialog } from "./components/RemovePersonDialog/RemovePersonDialog";
import {
  describeInvitation,
  describeMember,
  isJustMade,
  whomToAsk,
} from "./helpers";
import { useTeamMembersTab } from "./useTeamMembersTab";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  onAddPeople: () => void;
}

/** Who is in the team. Shown to people outside it too, inside its box. */
export function TeamMembersTab({ orgID, orgName, team, onAddPeople }: Props) {
  const {
    now,
    userID,
    ownerID,
    makerID,
    mayChange,
    members,
    shown,
    hiddenCount,
    showAll,
    hasSearch,
    query,
    setQuery,
    invited,
    opened,
    isOpenedOnlyAdmin,
    setOpenedID,
    removing,
    setRemovingID,
    isLoading,
    isError,
    refetch,
  } = useTeamMembersTab({ orgID, team });
  const teamName = teamInSentence(team.name);
  const isOutside = !team.is_member;

  if (team.is_default) {
    return (
      <div className="max-w-[46rem]">
        <GeneralMembers
          orgID={orgID}
          orgName={orgName}
          team={team}
          userID={userID}
        />
      </div>
    );
  }
  if (isError) {
    return (
      <ErrorCard
        context="team members"
        responseError={{ message: `We couldn't load ${team.name}'s members.` }}
        onRetry={() => refetch()}
      />
    );
  }
  if (isLoading) return <Skeleton className="h-40 w-full" />;

  const search = hasSearch ? (
    <SearchInput
      size="small"
      value={query}
      onChange={setQuery}
      placeholder={`Search ${countMembers(members.length)}`}
      aria-label={`Search ${countMembers(members.length)}`}
      className="min-w-0 flex-1"
    />
  ) : null;

  return (
    <div className="flex max-w-[46rem] flex-col gap-3">
      <NotAddedStrip orgID={orgID} team={team} members={members} />
      {/* A box around it has said how many they are. */}
      {isOutside && !mayChange ? null : (
        <div className="flex items-center justify-between gap-3">
          {isOutside ? (
            <Text variant="small" weight="medium" tone="secondary">
              Members of {teamName}
            </Text>
          ) : (
            (search ?? (
              <Text variant="body" tone="secondary">
                {countMembers(members.length)} of {teamName}
              </Text>
            ))
          )}
          {mayChange ? (
            <Button
              size={isOutside ? "xs" : "small"}
              leadingIcon={UserAdd01Icon}
              className="shrink-0"
              onClick={onAddPeople}
            >
              Add people
            </Button>
          ) : null}
        </div>
      )}
      {isOutside ? search : null}
      {shown.length ? (
        <ul className="flex flex-col divide-y divide-separator overflow-hidden rounded-lg border border-separator bg-surface">
          {shown.map((member) => {
            const isYou = member.user_id === userID;
            return (
              <MemberRow
                key={member.user_id}
                member={member}
                isYou={isYou}
                detail={describeMember({
                  member,
                  isYou,
                  teamName,
                  ownerOf: member.user_id === ownerID ? orgName : null,
                  isNewTeam: isJustMade(team.created_at, now),
                  isMaker: member.user_id === makerID,
                  now,
                })}
                onOpen={
                  mayChange && !isYou
                    ? () => setOpenedID(member.user_id)
                    : undefined
                }
              />
            );
          })}
        </ul>
      ) : (
        <Text variant="body" tone="secondary">
          Nobody in {teamName} matches &ldquo;{query.trim()}&rdquo;.
        </Text>
      )}
      {hiddenCount ? (
        <Button
          variant="secondary"
          size="small"
          className="self-start"
          onClick={showAll}
        >
          Show all {members.length}
        </Button>
      ) : null}
      {invited.map((invitation) => (
        <div key={invitation.id} className="flex items-start gap-2 px-1">
          <Icon
            icon={Mail01Icon}
            size={14}
            tone="muted"
            className="mt-0.5 shrink-0"
          />
          <Text variant="small" tone="muted" className="min-w-0 break-words">
            {describeInvitation(invitation, teamName, now)}
          </Text>
        </div>
      ))}
      {mayChange || isOutside ? null : (
        <Text variant="small" tone="muted" className="mx-1">
          To add someone or change the team, ask {whomToAsk(members, orgName)}.
        </Text>
      )}
      {opened ? (
        <PersonPanel
          key={opened.user_id}
          orgID={orgID}
          team={team}
          member={opened}
          isOnlyAdmin={isOpenedOnlyAdmin}
          onClose={() => setOpenedID(null)}
          onRemove={() => {
            setRemovingID(opened.user_id);
            setOpenedID(null);
          }}
        />
      ) : null}
      {removing ? (
        <RemovePersonDialog
          orgID={orgID}
          orgName={orgName}
          team={team}
          member={removing}
          onClose={() => setRemovingID(null)}
        />
      ) : null}
    </div>
  );
}
