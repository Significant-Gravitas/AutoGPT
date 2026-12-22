"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import {
  getGetV2ListWorkspacesQueryKey,
  useGetV2ListWorkspaces,
  usePostV2SelfJoinOpenWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { syncMemberTeams } from "@/services/org-team/member-teams";

import { getTotals, isAdminView, splitTeams } from "../../helpers";

interface Args {
  orgID: string;
}

export function useAllTeamsView({ orgID }: Args) {
  const queryClient = useQueryClient();
  const [joiningID, setJoiningID] = useState<string | null>(null);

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
    const result = await teamsQuery.refetch();
    if (result.data) syncMemberTeams(orgID, result.data);
    // Every other copy of the list, the settings page's among them.
    void queryClient.invalidateQueries({
      queryKey: getGetV2ListWorkspacesQueryKey(orgID),
    });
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
  };
}
