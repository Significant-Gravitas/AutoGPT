"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";

import { isTeamTab } from "../../helpers";
import { NotInTeam } from "../NotInTeam/NotInTeam";
import { TeamChatsTab } from "../TeamChatsTab/TeamChatsTab";
import { TeamMembersTab } from "../TeamMembersTab/TeamMembersTab";
import { TeamPlaceHeader } from "../TeamPlaceHeader/TeamPlaceHeader";
import { TeamUnavailable } from "../TeamUnavailable";
import { TeamWorkflowsTab } from "../TeamWorkflowsTab/TeamWorkflowsTab";
import { useTeamPlaceView } from "./useTeamPlaceView";

interface Props {
  orgID: string;
  orgName: string;
  teamID: string;
}

const MAIN_CLASS =
  "mx-auto flex w-full max-w-[1180px] flex-col gap-5 px-4 pb-16 pt-6 sm:px-8 md:px-12";

export function TeamPlaceView({ orgID, orgName, teamID }: Props) {
  const {
    team,
    isMember,
    tab,
    setTab,
    isLoading,
    isUnavailable,
    isError,
    refetch,
  } = useTeamPlaceView({ orgID, teamID });

  if (isUnavailable) {
    return (
      <main className={MAIN_CLASS}>
        <TeamUnavailable />
      </main>
    );
  }
  if (isError) {
    return (
      <main className={MAIN_CLASS}>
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
        <Skeleton className="h-10 w-64" />
        <Skeleton className="h-64 w-full" />
      </main>
    );
  }

  return (
    <main className={MAIN_CLASS}>
      <TeamPlaceHeader
        team={team}
        orgID={orgID}
        orgName={orgName}
        isMember={isMember}
      />
      {isMember ? (
        <TabsLine
          value={tab}
          onValueChange={(value) => {
            if (isTeamTab(value)) void setTab(value);
          }}
        >
          <TabsLineList>
            <TabsLineTrigger value="chats">Chats</TabsLineTrigger>
            <TabsLineTrigger value="workflows">Workflows</TabsLineTrigger>
            <TabsLineTrigger value="members">Members</TabsLineTrigger>
          </TabsLineList>
          <TabsLineContent value="chats" className="mt-4">
            <TeamChatsTab orgID={orgID} teamID={team.id} teamName={team.name} />
          </TabsLineContent>
          <TabsLineContent value="workflows" className="mt-4">
            <TeamWorkflowsTab
              orgID={orgID}
              teamID={team.id}
              teamName={team.name}
            />
          </TabsLineContent>
          <TabsLineContent value="members" className="mt-4">
            <TeamMembersTab orgID={orgID} orgName={orgName} team={team} />
          </TabsLineContent>
        </TabsLine>
      ) : (
        <NotInTeam orgID={orgID} team={team} />
      )}
    </main>
  );
}
