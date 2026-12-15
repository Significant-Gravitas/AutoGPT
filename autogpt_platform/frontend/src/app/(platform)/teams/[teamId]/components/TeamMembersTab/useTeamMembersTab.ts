"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useState } from "react";

import {
  getGetV2GetWorkspaceDetailsQueryKey,
  getGetV2ListWorkspacesQueryKey,
  getV2ListWorkspaces,
  useGetV2ListWorkspaceMembers,
  usePostV2LeaveWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { syncMemberTeams } from "@/services/org-team/member-teams";

import { sortMembers } from "./helpers";

interface Args {
  orgID: string;
  team: TeamResponse;
}

export function useTeamMembersTab({ orgID, team }: Args) {
  const router = useRouter();
  const queryClient = useQueryClient();
  const [isLeaveOpen, setIsLeaveOpen] = useState(false);

  const membersQuery = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData },
  });

  const { mutateAsync: leaveTeam, isPending: isLeaving } =
    usePostV2LeaveWorkspace({
      mutation: {
        onError: (error) => {
          toast({
            title: "Couldn't leave the team",
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive",
          });
        },
      },
    });

  async function handleLeaveConfirmed() {
    try {
      await leaveTeam({ orgId: orgID, wsId: team.id });
    } catch {
      // onError has told them; the dialog stays open to try again.
      return;
    }
    toast({ title: `You left ${team.name}`, variant: "success" });
    setIsLeaveOpen(false);
    try {
      const teams = await getV2ListWorkspaces(orgID);
      if (teams.status === 200) syncMemberTeams(orgID, teams.data);
    } catch {
      // They left all the same; the list catches up on its next read.
    } finally {
      void queryClient.invalidateQueries({
        queryKey: getGetV2ListWorkspacesQueryKey(orgID),
      });
      void queryClient.invalidateQueries({
        queryKey: getGetV2GetWorkspaceDetailsQueryKey(orgID, team.id),
      });
      router.push("/teams");
    }
  }

  return {
    members: sortMembers(membersQuery.data ?? []),
    isLoading: membersQuery.isLoading,
    isError: membersQuery.isError,
    refetch: membersQuery.refetch,
    canLeave: team.is_member && !team.is_default,
    isLeaveOpen,
    setIsLeaveOpen,
    isLeaving,
    handleLeaveConfirmed,
  };
}
