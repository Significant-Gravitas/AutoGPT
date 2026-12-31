"use client";

import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetOrganizationDetailsQueryKey,
  type getV2GetOrganizationDetailsResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { resolveOrgAvatarUrl } from "@/services/org-team/avatar";
import { useOrgTeamStore } from "@/services/org-team/store";

type Saved = Pick<OrgResponse, "name" | "description"> | LogoSaved;
type LogoSaved = Pick<OrgResponse, "avatar_url">;

// Shows what the server saved: on this page, and wherever the app lists
// organizations. Only what the request was about, as two can be under way and
// the later answer may be the older one.
export function useShowSavedOrg(orgId: string) {
  const queryClient = useQueryClient();

  return function showSavedOrg(saved: Saved) {
    queryClient.setQueryData<getV2GetOrganizationDetailsResponse>(
      getGetV2GetOrganizationDetailsQueryKey(orgId),
      (last) =>
        last?.status === 200
          ? { ...last, data: { ...last.data, ...saved } }
          : last,
    );
    const listed =
      "avatar_url" in saved
        ? { avatarUrl: resolveOrgAvatarUrl(saved.avatar_url ?? null) }
        : { name: saved.name };
    const { orgs, setOrgs } = useOrgTeamStore.getState();
    setOrgs(
      orgs.map((org) => (org.id === orgId ? { ...org, ...listed } : org)),
    );
  };
}
