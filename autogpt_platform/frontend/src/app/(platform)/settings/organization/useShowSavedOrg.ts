"use client";

import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetOrganizationDetailsQueryKey,
  type getV2GetOrganizationDetailsResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { resolveOrgAvatarUrl } from "@/services/org-team/avatar";
import { useOrgTeamStore } from "@/services/org-team/store";

// Shows an organization as the server saved it: on this page, and wherever
// the app lists organizations.
export function useShowSavedOrg() {
  const queryClient = useQueryClient();

  return function showSavedOrg(saved: OrgResponse) {
    queryClient.setQueryData<getV2GetOrganizationDetailsResponse>(
      getGetV2GetOrganizationDetailsQueryKey(saved.id),
      (last) => last && { ...last, status: 200, data: saved },
    );
    const { orgs, setOrgs } = useOrgTeamStore.getState();
    setOrgs(
      orgs.map((org) =>
        org.id === saved.id
          ? {
              ...org,
              name: saved.name,
              slug: saved.slug,
              avatarUrl: resolveOrgAvatarUrl(saved.avatar_url ?? null),
            }
          : org,
      ),
    );
  };
}
