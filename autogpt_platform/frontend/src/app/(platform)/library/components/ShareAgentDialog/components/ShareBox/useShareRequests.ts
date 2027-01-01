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

import { PRINCIPAL_TYPE_TEAM } from "../../helpers";

export interface Terms {
  capability: string;
  getsEveryChange: boolean;
  /** The version it keeps. Null: as it is when the server hears of it. */
  version: number | null;
}

/** The two calls that change who has a workflow. Each puts what the server
 *  answered in the list the box shows. */
export function useShareRequests(orgId: string, graphId: string) {
  const queryClient = useQueryClient();
  const queryKey = getGetV2ListGrantsOnAGraphQueryKey(orgId, graphId);
  const { mutateAsync: shareGraph } = usePostV2ShareGraphWithATeam();
  const { mutateAsync: revokeGrant } = useDeleteV2RevokeAGrant();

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

  // The server keeps one share for each team, so this also changes one.
  async function put(teamId: string, terms: Terms) {
    const response = await shareGraph({
      orgId,
      graphId,
      data: {
        principal_type: PRINCIPAL_TYPE_TEAM,
        principal_id: teamId,
        capability: terms.capability,
        follow_latest: terms.getsEveryChange,
        graph_version: terms.version,
      },
    });
    const grant = response.data as GrantResponse;
    await updateGrants((grants) =>
      grants.some(({ id }) => id === grant.id)
        ? grants.map((old) => (old.id === grant.id ? grant : old))
        : [...grants, grant],
    );
    return grant;
  }

  async function remove(grant: GrantResponse) {
    await revokeGrant({ orgId, graphId, grantId: grant.id });
    await updateGrants((grants) => grants.filter(({ id }) => id !== grant.id));
  }

  /** This share as the list has it now. Null when it's gone, and when the
   *  list couldn't be read: the one it had before proves nothing. */
  function listed(grant: GrantResponse) {
    const query =
      queryClient.getQueryState<getV2ListGrantsOnAGraphResponse>(queryKey);
    if (query?.status !== "success" || query.data?.status !== 200) return null;
    return query.data.data.grants.find(({ id }) => id === grant.id) ?? null;
  }

  return { put, remove, listed };
}
