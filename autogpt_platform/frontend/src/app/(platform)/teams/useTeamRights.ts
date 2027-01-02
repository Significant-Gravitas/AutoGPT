"use client";

import { useGetV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { useAuth } from "@/lib/auth/hooks/useAuth";

/** What the person may do to an organization's teams: its owner and admins
 *  change every team, a team's admins their own. Asks nothing for "", where
 *  no organization is open. */
export function useTeamRights(orgID: string) {
  const { user } = useAuth();
  const { data: members, isLoading } = useGetV2ListOrganizationMembers(orgID, {
    // It needn't be the one that is open.
    request: getTenantRequestInit(orgID, null),
    query: { select: okData, enabled: orgID !== "" },
  });
  const me = members?.find((member) => member.user_id === user?.id);
  const owner = members?.find((member) => member.is_owner) ?? null;
  const isOrgAdmin = Boolean(me?.is_owner || me?.is_admin);

  return {
    userID: user?.id ?? null,
    isOrgAdmin,
    // What they may do isn't known yet.
    isLoading,
    members: members ?? [],
    owner,
    ownerID: owner?.user_id ?? null,
    canChange: (team: TeamResponse) => isOrgAdmin || !!team.is_team_admin,
  };
}
