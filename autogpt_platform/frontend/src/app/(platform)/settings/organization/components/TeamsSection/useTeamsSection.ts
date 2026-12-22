"use client";

import { useState } from "react";

import {
  getGetV2ListWorkspaceMembersQueryKey,
  useDeleteV2DeleteWorkspace,
  useGetV2ListWorkspaces,
  usePostV2SelfJoinOpenWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { syncMemberTeams } from "@/services/org-team/member-teams";
import { useQueryClient } from "@tanstack/react-query";

interface Args {
  orgId: string;
}

export function useTeamsSection({ orgId }: Args) {
  const queryClient = useQueryClient();
  const [expandedTeamId, setExpandedTeamId] = useState<string | null>(null);
  // Rows whose member list is expanded. Independent of the manage panel:
  // per-row, multiple can be open at once, all collapsed by default.
  const [openMemberTeamIds, setOpenMemberTeamIds] = useState<Set<string>>(
    () => new Set(),
  );
  const [teamToDelete, setTeamToDelete] = useState<TeamResponse | null>(null);
  const [isCreateOpen, setIsCreateOpen] = useState(false);

  const teamsQuery = useGetV2ListWorkspaces(orgId, undefined, {
    query: {
      enabled: Boolean(orgId),
      select: (res) => res.data as TeamResponse[],
    },
  });

  const teams = teamsQuery.data ?? [];

  const { mutateAsync: joinTeam, isPending: isJoining } =
    usePostV2SelfJoinOpenWorkspace({
      mutation: {
        onError: (error) => {
          toast({
            title: "Couldn't join team",
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive",
          });
        },
      },
    });

  const { mutateAsync: deleteTeam, isPending: isDeleting } =
    useDeleteV2DeleteWorkspace({
      mutation: {
        onError: (error) => {
          toast({
            title: "Failed to delete team",
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive",
          });
        },
      },
    });

  async function refreshTeams() {
    const result = await teamsQuery.refetch();
    if (result.data) syncMemberTeams(orgId, result.data);
  }

  async function handleJoin(team: TeamResponse) {
    await joinTeam({ orgId, wsId: team.id });
    toast({ title: `Joined ${team.name}`, variant: "success" });
    await Promise.all([
      refreshTeams(),
      queryClient.invalidateQueries({
        queryKey: getGetV2ListWorkspaceMembersQueryKey(orgId, team.id),
      }),
    ]);
  }

  async function handleDeleteConfirmed() {
    if (!teamToDelete) return;
    await deleteTeam({ orgId, wsId: teamToDelete.id });
    toast({ title: `Deleted ${teamToDelete.name}`, variant: "success" });
    if (expandedTeamId === teamToDelete.id) {
      setExpandedTeamId(null);
    }
    setOpenMemberTeamIds((current) => {
      if (!current.has(teamToDelete.id)) return current;
      const next = new Set(current);
      next.delete(teamToDelete.id);
      return next;
    });
    setTeamToDelete(null);
    void refreshTeams();
  }

  function toggleExpanded(teamId: string) {
    setExpandedTeamId((current) => (current === teamId ? null : teamId));
  }

  function toggleMembers(teamId: string) {
    setOpenMemberTeamIds((current) => {
      const next = new Set(current);
      if (next.has(teamId)) {
        next.delete(teamId);
      } else {
        next.add(teamId);
      }
      return next;
    });
  }

  return {
    teams,
    isLoading: teamsQuery.isLoading,
    isError: teamsQuery.isError,
    refreshTeams,
    expandedTeamId,
    toggleExpanded,
    setExpandedTeamId,
    openMemberTeamIds,
    toggleMembers,
    teamToDelete,
    setTeamToDelete,
    isJoining,
    isDeleting,
    handleJoin,
    handleDeleteConfirmed,
    isCreateOpen,
    setIsCreateOpen,
  };
}
