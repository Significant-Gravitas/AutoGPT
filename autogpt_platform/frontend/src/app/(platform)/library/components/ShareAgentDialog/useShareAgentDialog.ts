"use client";

import {
  getGetV2ListGrantsOnAGraphQueryKey,
  useDeleteV2RevokeAGrant,
  useGetV2ListGrantsOnAGraph,
  usePostV2ShareGraphWithATeam,
} from "@/app/api/__generated__/endpoints/grants/grants";
import {
  getGetV2ListWorkspacesQueryKey,
  useGetV2ListWorkspaces,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { GrantListResponse } from "@/app/api/__generated__/models/grantListResponse";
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
  listedTeamId,
  PRINCIPAL_TYPE_TEAM,
  shareFailureNeedsRefresh,
  shareView,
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
      select: (res) => res.data as GrantListResponse,
      retry: false,
    },
  });
  // The server lets only the people who may share a workflow see its shares,
  // so a refusal there means this person can't share it either.
  const grantsError: unknown = grantsQuery.error;
  const isNotAllowed =
    grantsError instanceof ApiError && grantsError.status === 403;
  // Seeing the shares, the server also says whether they may share it, and
  // the team to join first when that would let them.
  const listing = grantsQuery.data;
  const teamsQuery = useGetV2ListWorkspaces(orgId ?? "", undefined, {
    query: {
      enabled: isEnabled && Boolean(orgId) && isOpen,
      select: (response) => response.data as TeamResponse[],
    },
  });
  const teams = teamsQuery.data ?? [];
  const selectedTeamId = listedTeamId(teamId, teams);

  const { mutateAsync: shareGraph, isPending: isSharing } =
    usePostV2ShareGraphWithATeam();
  const { mutateAsync: revokeGrant } = useDeleteV2RevokeAGrant();

  function invalidateGrants(organizationId: string) {
    queryClient.invalidateQueries({
      queryKey: getGetV2ListGrantsOnAGraphQueryKey(
        organizationId,
        agent.graph_id,
      ),
    });
  }

  function invalidateTeams(organizationId: string) {
    queryClient.invalidateQueries({
      queryKey: getGetV2ListWorkspacesQueryKey(organizationId),
    });
  }

  async function handleShare() {
    if (!isEnabled || !isOpen || !orgId || !selectedTeamId) return;
    try {
      await shareGraph({
        orgId,
        graphId: agent.graph_id,
        data: {
          principal_type: PRINCIPAL_TYPE_TEAM,
          principal_id: selectedTeamId,
          capability,
          follow_latest: followLatest,
          // Pin to the current version unless the sharer opts into "latest".
          graph_version: followLatest ? null : agent.graph_version,
        },
      });
      toast({ title: "Workflow shared" });
      setTeamId(null);
      invalidateGrants(orgId);
    } catch (error: unknown) {
      toast({
        title: "Failed to share workflow",
        description:
          error instanceof Error ? error.message : "Please try again.",
        variant: "destructive",
      });
      if (shareFailureNeedsRefresh(error)) {
        invalidateGrants(orgId);
        invalidateTeams(orgId);
      }
    }
  }

  async function handleJoined() {
    if (!orgId) return;
    const [teamsResult] = await Promise.all([
      teamsQuery.refetch(),
      grantsQuery.refetch(),
    ]);
    if (teamsResult.data) syncMemberTeams(orgId, teamsResult.data);
  }

  async function handleRevoke(grantId: string) {
    if (!isEnabled || !isOpen || !orgId) return;
    try {
      await revokeGrant({ orgId, graphId: agent.graph_id, grantId });
      toast({ title: "Access revoked" });
      invalidateGrants(orgId);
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
    view: shareView({ isNotAllowed, isError: grantsQuery.isError, listing }),
    isLoadingTeams: teamsQuery.isLoading,
    teamId: selectedTeamId,
    setTeamId,
    capability,
    setCapability,
    followLatest,
    setFollowLatest,
    grants: listing?.grants ?? [],
    isLoadingGrants: grantsQuery.isLoading,
    isGrantsError: grantsQuery.isError,
    isSharing,
    canShare:
      isEnabled &&
      isOpen &&
      !isNotAllowed &&
      Boolean(orgId) &&
      Boolean(selectedTeamId) &&
      !teamsQuery.isLoading &&
      !teamsQuery.isError,
    handleShare,
    handleJoined,
    handleRevoke,
  };
}
