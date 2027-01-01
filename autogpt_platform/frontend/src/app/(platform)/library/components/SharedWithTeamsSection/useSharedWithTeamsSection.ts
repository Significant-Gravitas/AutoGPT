"use client";

import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useReceivedGrants } from "@/services/org-team/useReceivedGrants";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";

import { activeOrganizationName, isTeamOrg } from "../ShareAgentDialog/helpers";

export function useSharedWithTeamsSection() {
  const orgId = useOrgTeamStore((s) => s.activeOrgID);
  const allTeams = useOrgTeamStore((s) => s.teams);
  const inTeamOrg = useOrgTeamStore(isTeamOrg);
  const organizationName = useOrgTeamStore(activeOrganizationName);
  const isEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const teams = allTeams.filter((team) => team.orgId === orgId);
  const { received, couldNotLoad, isRetrying, retry } = useReceivedGrants({
    orgId,
    isShown: isEnabled && inTeamOrg && teams.length > 0,
  });
  // Only other teams' workflows: one of a team they're in is among their own.
  const grants = received.filter(
    (grant) => !teams.some((team) => team.id === grant.from_team_id),
  );

  return {
    orgId,
    organizationName,
    grants,
    teamOf: (grant: ReceivedGrantResponse) =>
      teams.find((team) => team.id === grant.principal_id),
    couldNotLoad,
    isRetrying,
    retry,
  };
}
