"use client";

import { useGetV2ListGrantsSharedWithMyTeams } from "@/app/api/__generated__/endpoints/grants/grants";
import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";

export function useSharedWithTeamsSection() {
  const orgId = useOrgTeamStore((s) => s.activeOrgID);
  const allTeams = useOrgTeamStore((s) => s.teams);
  const isTeamOrg = useOrgTeamStore((s) =>
    s.orgs.some((org) => org.id === s.activeOrgID && !org.isPersonal),
  );
  const isEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const teams = allTeams.filter((team) => team.orgId === orgId);
  const isShown = isEnabled && isTeamOrg && teams.length > 0;

  const query = useGetV2ListGrantsSharedWithMyTeams(orgId ?? "", {
    query: {
      enabled: isShown && Boolean(orgId),
      select: (res) => res.data as ReceivedGrantResponse[],
    },
  });

  return {
    isShown,
    teams,
    grants: isShown ? (query.data ?? []) : [],
    isLoading: query.isLoading,
    isError: query.isError,
  };
}
