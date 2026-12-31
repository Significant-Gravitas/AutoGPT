"use client";

import { useState } from "react";

import {
  useGetV2ListWorkspaces,
  usePostV2SelfJoinOpenWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";

import { getTotals, isAdminView, splitTeams } from "../../helpers";
import { useArrivalMarker } from "../../useArrivalMarker";
import { useRefreshTeams } from "../../useRefreshTeams";
import { useTeamRights } from "../../useTeamRights";

interface Args {
  orgID: string;
}

export function useAllTeamsView({ orgID }: Args) {
  const [joiningID, setJoiningID] = useState<string | null>(null);

  const { isOrgAdmin } = useTeamRights(orgID);
  const [isNewTeamOpen, setIsNewTeamOpen] = useArrivalMarker("new");
  const refreshTeams = useRefreshTeams(orgID);

  const teamsQuery = useGetV2ListWorkspaces(
    orgID,
    { detail: "full" },
    { query: { select: okData } },
  );
  const teams = teamsQuery.data ?? [];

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

  async function handleJoin(team: TeamResponse) {
    setJoiningID(team.id);
    try {
      await joinTeam({ orgId: orgID, wsId: team.id });
    } catch {
      // onError has told them.
      setJoiningID(null);
      return;
    }
    toast({ title: `You joined ${team.name}`, variant: "success" });
    await refreshTeams(team.id);
    setJoiningID(null);
  }

  return {
    ...splitTeams(teams),
    isAdminView: isAdminView(teams),
    totals: getTotals(teams),
    isLoading: teamsQuery.isLoading,
    isError: teamsQuery.isError,
    refetch: teamsQuery.refetch,
    joiningID,
    handleJoin,
    isOrgAdmin,
    isNewTeamOpen: isOrgAdmin && isNewTeamOpen,
    setIsNewTeamOpen,
  };
}
