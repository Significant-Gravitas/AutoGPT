"use client";

import { useState } from "react";

import {
  useGetV2ListWorkspaces,
  usePostV2SelfJoinOpenWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useOrgTeamStore } from "@/services/org-team/store";

import { countLabel, groupTeams, whoCanStart } from "../../helpers";
import { useArrivalMarker } from "../../useArrivalMarker";
import { useRefreshTeams } from "../../useRefreshTeams";
import { useTeamRights } from "../../useTeamRights";

interface Args {
  orgID: string;
}

export function useAllTeamsView({ orgID }: Args) {
  const [joiningIDs, setJoiningIDs] = useState<string[]>([]);
  const [joinedIDs, setJoinedIDs] = useState<string[]>([]);

  const org = useOrgTeamStore((state) =>
    state.orgs.find((each) => each.id === orgID),
  );
  const { isOrgAdmin, members } = useTeamRights(orgID);
  const [isNewTeamOpen, setIsNewTeamOpen] = useArrivalMarker("new");
  const refreshTeams = useRefreshTeams(orgID);

  const teamsQuery = useGetV2ListWorkspaces(
    orgID,
    { detail: "full" },
    { query: { select: okData } },
  );
  const teams = teamsQuery.data;
  const groups = groupTeams(teams ?? [], joinedIDs);

  const { mutateAsync: joinTeam } = usePostV2SelfJoinOpenWorkspace({
    mutation: {
      onError: (error) => {
        toast({
          title: "Couldn't join the team",
          description:
            error instanceof Error ? error.message : "Please try again.",
          variant: "destructive",
        });
      },
    },
  });

  function hasJoined(team: TeamResponse) {
    return team.is_member && joinedIDs.includes(team.id);
  }

  async function join(team: TeamResponse) {
    setJoiningIDs((ids) => [...ids, team.id]);
    try {
      await joinTeam({ orgId: orgID, wsId: team.id });
      setJoinedIDs((ids) => [...ids, team.id]);
      toast({
        title: `You joined ${team.name}`,
        description: "It's with your teams now.",
        variant: "success",
      });
      await refreshTeams(team.id);
    } catch {
      // onError has told them.
    } finally {
      setJoiningIDs((ids) => ids.filter((id) => id !== team.id));
    }
  }

  return {
    avatarUrl: org?.avatarUrl ?? null,
    facts: [
      ...(org ? [countLabel(org.memberCount, "member")] : []),
      ...(teams ? [countLabel(teams.length, "team")] : []),
    ],
    ...groups,
    openCount: groups.open.filter((team) => !team.is_member).length,
    isOnlyGeneral: teams?.length === 1,
    whoCanStart: isOrgAdmin ? "" : whoCanStart(members),
    isLoading: teamsQuery.isLoading,
    isError: teamsQuery.isError && !teams,
    refetch: teamsQuery.refetch,
    hasJoined,
    isJoining: (team: TeamResponse) => joiningIDs.includes(team.id),
    join: (team: TeamResponse) => void join(team),
    isOrgAdmin,
    isNewTeamOpen: isOrgAdmin && isNewTeamOpen,
    setIsNewTeamOpen,
  };
}
