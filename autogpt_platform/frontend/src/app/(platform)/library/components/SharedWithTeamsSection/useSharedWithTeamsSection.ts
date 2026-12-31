"use client";

import { useState } from "react";

import { useGetV2ListGrantsSharedWithMyTeams } from "@/app/api/__generated__/endpoints/grants/grants";
import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";

import { useForgetWhenRefused } from "../../hooks/useForgetWhenRefused";
import { activeOrganizationName, isTeamOrg } from "../ShareAgentDialog/helpers";

const SHOWN_AT_FIRST = 6;

export function useSharedWithTeamsSection() {
  const orgId = useOrgTeamStore((s) => s.activeOrgID);
  const allTeams = useOrgTeamStore((s) => s.teams);
  const inTeamOrg = useOrgTeamStore(isTeamOrg);
  const organizationName = useOrgTeamStore(activeOrganizationName);
  const isEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const [isExpanded, setIsExpanded] = useState(false);
  const teams = allTeams.filter((team) => team.orgId === orgId);
  const isShown = isEnabled && inTeamOrg && teams.length > 0;

  const query = useGetV2ListGrantsSharedWithMyTeams(orgId ?? "", {
    query: {
      enabled: isShown && Boolean(orgId),
      select: (res) => res.data as ReceivedGrantResponse[],
    },
  });
  const isRefused = useForgetWhenRefused(query);
  const received = isShown && !isRefused ? (query.data ?? []) : [];
  // Only other teams' workflows: one of a team they're in is among their own.
  // The server names each that opens, so one without a name opens nothing.
  const grants = received.filter(
    (grant) =>
      grant.graph_name !== null &&
      !teams.some((team) => team.id === grant.from_team_id),
  );

  return {
    orgId,
    organizationName,
    grants,
    shownGrants: isExpanded ? grants : grants.slice(0, SHOWN_AT_FIRST),
    teamOf: (grant: ReceivedGrantResponse) =>
      teams.find((team) => team.id === grant.principal_id),
    hasMore: !isExpanded && grants.length > SHOWN_AT_FIRST,
    showAll: () => setIsExpanded(true),
    couldNotLoad: isShown && query.isError && !query.data && !isRefused,
    isRetrying: query.isFetching,
    retry: () => void query.refetch(),
  };
}
