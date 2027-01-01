"use client";

import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";

import { AddPeopleDialog } from "../../../components/AddPeopleDialog/AddPeopleDialog";
import { LeaveTeamDialog } from "../../../components/LeaveTeamDialog/LeaveTeamDialog";
import { TeamSettingsDialog } from "../../../components/TeamSettingsDialog/TeamSettingsDialog";
import { isTeamTab } from "../../helpers";
import { NotInTeam } from "../NotInTeam/NotInTeam";
import { TeamElsewhere } from "../TeamElsewhere/TeamElsewhere";
import { TeamChatsTab } from "../TeamChatsTab/TeamChatsTab";
import { TeamExpertsTab } from "../TeamExpertsTab/TeamExpertsTab";
import { TeamMembersTab } from "../TeamMembersTab/TeamMembersTab";
import { TeamPlaceHeader } from "../TeamPlaceHeader/TeamPlaceHeader";
import { TeamPlaceSkeleton } from "../TeamPlaceSkeleton";
import { TeamUnavailable } from "../TeamUnavailable";
import { TeamWorkflowsTab } from "../TeamWorkflowsTab/TeamWorkflowsTab";
import { useTeamPlaceView } from "./useTeamPlaceView";

interface Props {
  orgID: string;
  orgName: string;
  teamID: string;
}

export const MAIN_CLASS =
  "mx-auto flex w-full max-w-[1180px] flex-col gap-5 px-4 pb-16 pt-6 sm:px-8 md:px-12";

export function TeamPlaceView({ orgID, orgName, teamID }: Props) {
  const {
    team,
    isMember,
    tab,
    setTab,
    hasExpertsTab,
    isLoading,
    isUnavailable,
    isError,
    readAt,
    isStale,
    refetch,
    canChange,
    dialog,
    setDialog,
    handleLeft,
    within,
  } = useTeamPlaceView({ orgID, teamID });

  const tabTitle = (
    <OrganizationTabTitle page={team?.name ?? "Team"} plain="Team" />
  );

  if (isUnavailable) {
    return (
      <TeamElsewhere
        teamID={teamID}
        within={within}
        otherwise={
          <main className={MAIN_CLASS}>
            {tabTitle}
            <TeamUnavailable />
          </main>
        }
      />
    );
  }
  if (isError) {
    return (
      <main className={MAIN_CLASS}>
        {tabTitle}
        <ErrorCard
          context="team"
          responseError={{ message: "We couldn't load this team." }}
          onRetry={() => refetch()}
        />
      </main>
    );
  }
  if (isLoading || !team) {
    return (
      <main className={MAIN_CLASS}>
        {tabTitle}
        <TeamPlaceSkeleton />
      </main>
    );
  }

  return (
    <main className={MAIN_CLASS}>
      {tabTitle}
      <TeamPlaceHeader
        team={team}
        orgName={orgName}
        onEdit={canChange ? () => setDialog("settings") : null}
      />
      {isMember ? (
        <TabsLine
          variant="compact"
          value={tab}
          onValueChange={(value) => {
            if (isTeamTab(value)) void setTab(value);
          }}
        >
          <TabsLineList>
            <TabsLineTrigger value="chats">Chats</TabsLineTrigger>
            {hasExpertsTab ? (
              <TabsLineTrigger value="experts">Experts</TabsLineTrigger>
            ) : null}
            <TabsLineTrigger value="workflows">Workflows</TabsLineTrigger>
            <TabsLineTrigger value="members">Members</TabsLineTrigger>
          </TabsLineList>
          <TabsLineContent value="chats" className="mt-5">
            <TeamChatsTab
              orgID={orgID}
              orgName={orgName}
              team={team}
              onOpenTab={(next) => void setTab(next)}
              onAddPeople={() => setDialog("add-people")}
              onLeave={() => setDialog("leave")}
            />
          </TabsLineContent>
          <TabsLineContent value="experts" className="mt-5">
            <TeamExpertsTab orgID={orgID} orgName={orgName} team={team} />
          </TabsLineContent>
          <TabsLineContent value="workflows" className="mt-5">
            <TeamWorkflowsTab
              orgID={orgID}
              teamID={team.id}
              teamName={team.name}
            />
          </TabsLineContent>
          <TabsLineContent value="members" className="mt-5">
            <TeamMembersTab
              orgID={orgID}
              orgName={orgName}
              team={team}
              onAddPeople={() => setDialog("add-people")}
            />
          </TabsLineContent>
        </TabsLine>
      ) : (
        <NotInTeam
          orgID={orgID}
          orgName={orgName}
          team={team}
          readAt={readAt}
          isStale={isStale}
          onReadAgain={() => void refetch()}
          onAddPeople={() => setDialog("add-people")}
        />
      )}
      {dialog === "settings" ? (
        <TeamSettingsDialog
          orgID={orgID}
          orgName={orgName}
          team={team}
          onClose={() => setDialog(null)}
        />
      ) : null}
      {dialog === "leave" ? (
        <LeaveTeamDialog
          orgID={orgID}
          orgName={orgName}
          team={team}
          onClose={() => setDialog(null)}
          onLeft={handleLeft}
        />
      ) : null}
      {dialog === "add-people" ? (
        <AddPeopleDialog
          orgID={orgID}
          orgName={orgName}
          team={team}
          onClose={() => setDialog(null)}
        />
      ) : null}
    </main>
  );
}
