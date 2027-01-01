"use client";

import { useState } from "react";

import { usePostV2SelfJoinOpenWorkspace } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";

import { useRefreshTeams } from "../../useRefreshTeams";

/** Joining teams from the list. `joinedIDs`: the ones joined on this visit. */
export function useJoinTeams(orgID: string) {
  const [joiningIDs, setJoiningIDs] = useState<string[]>([]);
  const [joinedIDs, setJoinedIDs] = useState<string[]>([]);
  const refreshTeams = useRefreshTeams(orgID);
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
    joinedIDs,
    isJoining: (team: TeamResponse) => joiningIDs.includes(team.id),
    join: (team: TeamResponse) => void join(team),
  };
}
