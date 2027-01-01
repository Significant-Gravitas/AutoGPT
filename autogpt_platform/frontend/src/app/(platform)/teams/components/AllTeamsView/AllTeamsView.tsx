"use client";

import { PlusSignIcon } from "@hugeicons/core-free-icons";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { useHasPlaceChip } from "@/app/(platform)/PlatformChrome/components/PlaceChip/useHasPlaceChip";
import { cn } from "@/lib/utils";

import { MAX_TEAM_NAME_LENGTH } from "../../helpers";
import { AddPeopleDialog } from "../AddPeopleDialog/AddPeopleDialog";
import { AllTeamsHead } from "../AllTeamsHead/AllTeamsHead";
import { GroupRow } from "../GroupRow/GroupRow";
import { LeaveTeamDialog } from "../LeaveTeamDialog/LeaveTeamDialog";
import { NewTeamDialog } from "../NewTeamDialog/NewTeamDialog";
import { NoTeamMatches } from "../NoTeamMatches/NoTeamMatches";
import { OnlyGeneral } from "../OnlyGeneral/OnlyGeneral";
import { TeamGroup } from "../TeamGroup/TeamGroup";
import { TeamRowMenu } from "../TeamRowMenu/TeamRowMenu";
import { TeamSettingsDialog } from "../TeamSettingsDialog/TeamSettingsDialog";
import { TeamsMovedNote } from "../TeamsMovedNote/TeamsMovedNote";
import { useAllTeamsView } from "./useAllTeamsView";

interface Props {
  orgID: string;
  orgName: string;
}

export function AllTeamsView({ orgID, orgName }: Props) {
  const {
    avatarUrl,
    facts,
    about,
    own,
    open,
    openCount,
    privateOnes,
    isOnlyGeneral,
    isInEveryOpenTeam,
    hasSearch,
    query,
    setQuery,
    missed,
    whoCanStart,
    isLoading,
    isError,
    refetch,
    hasJoined,
    isJoining,
    join,
    isOrgAdmin,
    areRightsLoading,
    isNewTeamOpen,
    newTeamName,
    openNewTeam,
    closeNewTeam,
    canChange,
    dialog,
    openDialog,
    closeDialog,
  } = useAllTeamsView({ orgID, orgName });
  const hasPlaceChip = useHasPlaceChip();

  function renderRow(team: TeamResponse) {
    return (
      <GroupRow
        key={team.id}
        team={team}
        orgName={orgName}
        hasJoined={hasJoined(team)}
        isJoining={isJoining(team)}
        onJoin={join}
        menu={
          canChange(team) ? (
            <TeamRowMenu team={team} onOpenDialog={openDialog} />
          ) : null
        }
      />
    );
  }

  return (
    <main className="mx-auto flex w-full max-w-[1180px] flex-col gap-5 px-4 pt-6 pb-16 sm:px-8 md:px-12">
      <div className="flex flex-col gap-2">
        {/* On a phone the name stands beside the organization's chip. */}
        <Text
          variant="small"
          tone="muted"
          className={cn("mx-1", hasPlaceChip && "max-md:sr-only")}
        >
          All teams
        </Text>
        {areRightsLoading ? null : <TeamsMovedNote canMakeTeams={isOrgAdmin} />}
        <AllTeamsHead
          orgName={orgName}
          avatarUrl={avatarUrl}
          facts={facts}
          about={about}
          action={
            isOrgAdmin ? (
              <Button
                size="small"
                leadingIcon={PlusSignIcon}
                className="shrink-0"
                onClick={() => openNewTeam()}
              >
                New team
              </Button>
            ) : null
          }
        />
      </div>

      {isError ? (
        <ErrorCard
          context="teams"
          responseError={{ message: "Couldn't load the teams." }}
          onRetry={() => refetch()}
        />
      ) : isLoading ? (
        <Skeleton className="h-64 w-full" />
      ) : (
        <>
          {hasSearch ? (
            <SearchInput
              size="small"
              placeholder="Search teams"
              value={query}
              onChange={setQuery}
              maxLength={MAX_TEAM_NAME_LENGTH}
              className="md:w-64"
            />
          ) : null}
          {missed ? (
            <NoTeamMatches
              query={missed}
              canMakeTeams={isOrgAdmin}
              whoCanStart={whoCanStart}
              onNewTeam={openNewTeam}
              onClear={() => setQuery("")}
            />
          ) : null}
          {own.length ? (
            <TeamGroup
              title={isOnlyGeneral ? "Teams" : "Your teams"}
              count={own.length}
            >
              {own.map(renderRow)}
            </TeamGroup>
          ) : null}
          {isOnlyGeneral && !areRightsLoading ? (
            <OnlyGeneral seesEveryTeam={isOrgAdmin} whoCanStart={whoCanStart} />
          ) : null}
          {open.length ? (
            <TeamGroup
              title="Teams you can join"
              count={openCount}
              hint="Join a team to use its workflows and start chats in it. Its members will see that you joined."
            >
              {open.map(renderRow)}
            </TeamGroup>
          ) : null}
          {isInEveryOpenTeam ? (
            <Text variant="small" tone="muted" className="mx-1">
              You&apos;re in every team you can join.
            </Text>
          ) : null}
          {privateOnes.length ? (
            <TeamGroup
              title="Private teams you're not in"
              count={privateOnes.length}
            >
              {privateOnes.map(renderRow)}
            </TeamGroup>
          ) : null}
        </>
      )}
      {isNewTeamOpen ? (
        <NewTeamDialog
          orgID={orgID}
          orgName={orgName}
          startingName={newTeamName}
          onClose={closeNewTeam}
        />
      ) : null}
      {dialog?.kind === "settings" ? (
        <TeamSettingsDialog
          orgID={orgID}
          orgName={orgName}
          team={dialog.team}
          onClose={closeDialog}
        />
      ) : null}
      {dialog?.kind === "people" ? (
        <AddPeopleDialog
          orgID={orgID}
          orgName={orgName}
          team={dialog.team}
          onClose={closeDialog}
        />
      ) : null}
      {dialog?.kind === "leave" ? (
        <LeaveTeamDialog
          orgID={orgID}
          orgName={orgName}
          team={dialog.team}
          onClose={closeDialog}
        />
      ) : null}
    </main>
  );
}
