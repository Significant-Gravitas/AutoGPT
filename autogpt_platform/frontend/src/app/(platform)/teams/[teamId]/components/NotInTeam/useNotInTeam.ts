"use client";

import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetWorkspaceDetailsQueryKey,
  getGetV2ListWorkspacesQueryKey,
  getV2ListWorkspaces,
  usePostV2SelfJoinOpenWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { syncMemberTeams } from "@/services/org-team/member-teams";

interface Args {
  orgID: string;
  team: TeamResponse;
}

export function useNotInTeam({ orgID, team }: Args) {
  const queryClient = useQueryClient();
  const { mutateAsync: joinTeam, isPending: isJoining } =
    usePostV2SelfJoinOpenWorkspace({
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

  async function join() {
    try {
      await joinTeam({ orgId: orgID, wsId: team.id });
    } catch {
      // onError has told them.
      return;
    }
    toast({ title: `You joined ${team.name}`, variant: "success" });
    try {
      const teams = await getV2ListWorkspaces(orgID);
      if (teams.status === 200) syncMemberTeams(orgID, teams.data);
    } catch {
      // They joined all the same; the list catches up on its next read.
    } finally {
      // The page becomes the member's own once the team reads back.
      await Promise.all([
        queryClient.invalidateQueries({
          queryKey: getGetV2GetWorkspaceDetailsQueryKey(orgID, team.id),
        }),
        queryClient.invalidateQueries({
          queryKey: getGetV2ListWorkspacesQueryKey(orgID),
        }),
      ]);
    }
  }

  return { join, isJoining };
}
