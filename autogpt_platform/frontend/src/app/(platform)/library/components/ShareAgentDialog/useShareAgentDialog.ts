"use client";

import {
  getGetV2ListGrantsOnAGraphQueryKey,
  useDeleteV2RevokeAGrant,
  useGetV2ListGrantsOnAGraph,
  usePostV2ShareGraphWithATeam,
} from "@/app/api/__generated__/endpoints/grants/grants";
import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { syncMemberTeams } from "@/services/org-team/member-teams";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import {
  GrantCapability,
  PRINCIPAL_TYPE_TEAM,
  teamToJoinFirst,
} from "./helpers";

export function useShareAgentDialog(agent: LibraryAgent, isOpen: boolean) {
  const isEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const orgId = useOrgTeamStore((s) => s.activeOrgID);

  const [teamId, setTeamId] = useState<string | null>(null);
  const [capability, setCapability] = useState<string>(GrantCapability.Execute);
  const [followLatest, setFollowLatest] = useState(false);

  const grantsQuery = useGetV2ListGrantsOnAGraph(orgId ?? "", agent.graph_id, {
    query: {
      enabled: isEnabled && Boolean(orgId) && isOpen,
      select: (res) => res.data as GrantResponse[],
      retry: false,
    },
  });
  // The server lets only the people who may share a workflow see its shares,
  // so a refusal there means this person can't share it either.
  const grantsError: unknown = grantsQuery.error;
  const isNotAllowed =
    grantsError instanceof ApiError && grantsError.status === 403;
  const teamsQuery = useGetV2ListWorkspaces(orgId ?? "", {
    query: {
      enabled: isEnabled && Boolean(orgId) && isOpen,
      select: (response) => response.data as TeamResponse[],
    },
  });
  const teams = teamsQuery.data ?? [];
  // Seeing the shares from outside the workflow's team means they may stop
  // them, but must join the team to share it.
  const teamToJoin = grantsQuery.isSuccess
    ? teamToJoinFirst(teams, agent.team_id)
    : null;

  const { mutateAsync: shareGraph, isPending: isSharing } =
    usePostV2ShareGraphWithATeam();
  const { mutateAsync: revokeGrant } = useDeleteV2RevokeAGrant();

  function invalidateGrants() {
    if (!orgId) return;
    queryClient.invalidateQueries({
      queryKey: getGetV2ListGrantsOnAGraphQueryKey(orgId, agent.graph_id),
    });
  }

  async function handleShare() {
    if (!isEnabled || !isOpen || !orgId || !teamId) return;
    try {
      await shareGraph({
        orgId,
        graphId: agent.graph_id,
        data: {
          principal_type: PRINCIPAL_TYPE_TEAM,
          principal_id: teamId,
          capability,
          follow_latest: followLatest,
          // Pin to the current version unless the sharer opts into "latest".
          graph_version: followLatest ? null : agent.graph_version,
        },
      });
      toast({ title: "Workflow shared" });
      setTeamId(null);
      invalidateGrants();
    } catch (error: unknown) {
      toast({
        title: "Failed to share workflow",
        description:
          error instanceof Error ? error.message : "Please try again.",
        variant: "destructive",
      });
    }
  }

  async function handleJoined() {
    if (!orgId) return;
    const result = await teamsQuery.refetch();
    if (result.data) syncMemberTeams(orgId, result.data);
  }

  async function handleRevoke(grantId: string) {
    if (!isEnabled || !isOpen || !orgId) return;
    try {
      await revokeGrant({ orgId, graphId: agent.graph_id, grantId });
      toast({ title: "Access revoked" });
      invalidateGrants();
    } catch (error: unknown) {
      toast({
        title: "Failed to revoke access",
        description:
          error instanceof Error ? error.message : "Please try again.",
        variant: "destructive",
      });
    }
  }

  return {
    isEnabled,
    orgId,
    teams,
    teamToJoin,
    isLoadingTeams: teamsQuery.isLoading,
    teamId,
    setTeamId,
    capability,
    setCapability,
    followLatest,
    setFollowLatest,
    grants: grantsQuery.data ?? [],
    isLoadingGrants: grantsQuery.isLoading,
    isGrantsError: grantsQuery.isError,
    isNotAllowed,
    isSharing,
    canShare:
      isEnabled &&
      isOpen &&
      !isNotAllowed &&
      Boolean(orgId) &&
      Boolean(teamId) &&
      !teamsQuery.isLoading &&
      !teamsQuery.isError,
    handleShare,
    handleJoined,
    handleRevoke,
  };
}
