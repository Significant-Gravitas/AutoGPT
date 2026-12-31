"use client";

import {
  getGetV2ListGrantsOnAGraphQueryKey,
  type getV2ListGrantsOnAGraphResponse,
  useDeleteV2RevokeAGrant,
  usePostV2ShareGraphWithATeam,
} from "@/app/api/__generated__/endpoints/grants/grants";
import type { GrantListResponse } from "@/app/api/__generated__/models/grantListResponse";
import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { PRINCIPAL_TYPE_TEAM, shareFailureNeedsTeams } from "../../helpers";

interface Args {
  orgId: string;
  graphId: string;
  refresh: () => void;
  refreshTeams: () => void;
}

export interface Terms {
  capability: string;
  getsEveryChange: boolean;
}

/** Sharing and stopping. Whether it worked or not, the list is asked for
 *  again: an answer that got lost may still have changed it. */
export function useShareActions({
  orgId,
  graphId,
  refresh,
  refreshTeams,
}: Args) {
  const queryClient = useQueryClient();
  const queryKey = getGetV2ListGrantsOnAGraphQueryKey(orgId, graphId);
  const [justSharedIds, setJustSharedIds] = useState<string[]>([]);
  const [failedTeamId, setFailedTeamId] = useState<string | null>(null);
  const [failedStopId, setFailedStopId] = useState<string | null>(null);
  const { mutateAsync: shareGraph, isPending: isSharing } =
    usePostV2ShareGraphWithATeam();
  const { mutateAsync: revokeGrant, isPending: isStopping } =
    useDeleteV2RevokeAGrant();

  async function updateGrants(
    update: (grants: GrantResponse[]) => GrantResponse[],
  ) {
    await queryClient.cancelQueries({ queryKey });
    queryClient.setQueryData<getV2ListGrantsOnAGraphResponse>(
      queryKey,
      (cached) => {
        if (cached?.status !== 200) return cached;
        const listing: GrantListResponse = cached.data;
        return {
          ...cached,
          data: { ...listing, grants: update(listing.grants) },
        };
      },
    );
  }

  async function share(teamId: string, terms: Terms) {
    setFailedTeamId(null);
    setFailedStopId(null);
    try {
      const response = await shareGraph({
        orgId,
        graphId,
        data: {
          principal_type: PRINCIPAL_TYPE_TEAM,
          principal_id: teamId,
          capability: terms.capability,
          follow_latest: terms.getsEveryChange,
          // The server takes the workflow as it is when this arrives, which
          // is what "as it is today" promises.
          graph_version: null,
        },
      });
      const grant = response.data as GrantResponse;
      await updateGrants((grants) => [
        ...grants.filter(({ id }) => id !== grant.id),
        grant,
      ]);
      setJustSharedIds((ids) => [...ids, grant.id]);
      return true;
    } catch (error: unknown) {
      setFailedTeamId(teamId);
      if (shareFailureNeedsTeams(error)) refreshTeams();
      return false;
    } finally {
      refresh();
    }
  }

  async function stop(grantId: string) {
    setFailedStopId(null);
    try {
      await revokeGrant({ orgId, graphId, grantId });
      await updateGrants((grants) => grants.filter(({ id }) => id !== grantId));
    } catch {
      setFailedStopId(grantId);
    } finally {
      refresh();
    }
  }

  return {
    share,
    stop,
    isSharing,
    isStopping,
    justSharedIds,
    failedTeamId,
    clearShareFailure: () => setFailedTeamId(null),
    failedStopId,
  };
}
