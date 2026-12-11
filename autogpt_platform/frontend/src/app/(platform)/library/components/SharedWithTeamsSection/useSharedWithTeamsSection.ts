"use client";

import { useGetV2ListGrantsSharedWithMyTeams } from "@/app/api/__generated__/endpoints/grants/grants";
import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";

export function useSharedWithTeamsSection() {
  const orgId = useOrgTeamStore((s) => s.activeOrgID);
  const hasTeams = useOrgTeamStore((s) => s.teams.length > 0);
  const isTeamOrg = useOrgTeamStore((s) =>
    s.orgs.some((org) => org.id === s.activeOrgID && !org.isPersonal),
  );
  const isEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const isShown = isEnabled && isTeamOrg && hasTeams;

  const query = useGetV2ListGrantsSharedWithMyTeams(orgId ?? "", {
    query: {
      enabled: isShown && Boolean(orgId),
      select: (res) => res.data as ReceivedGrantResponse[],
    },
  });

  return {
    hasTeams: isShown,
    grants: isEnabled ? (query.data ?? []) : [],
    isLoading: query.isLoading,
    isError: query.isError,
  };
}
