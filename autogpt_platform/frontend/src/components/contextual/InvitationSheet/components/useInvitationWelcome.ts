import {
  useGetV2ListOrganizationMembers,
  useGetV2ListWorkspaces,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";

import { toWelcomePeople, toWelcomeTeams } from "../helpers";

/** The teams and people of an organization just joined, before it is open. */
export function useInvitationWelcome(orgId: string, invitedBy: string | null) {
  const { user } = useAuth();
  const request = getTenantRequestInit(orgId, null);
  const teams = useGetV2ListWorkspaces(orgId, undefined, {
    request,
    query: { select: okData, retry: 1 },
  });
  const members = useGetV2ListOrganizationMembers(orgId, {
    request,
    query: { select: okData, retry: 1 },
  });

  return {
    isLoading: teams.isLoading || members.isLoading,
    teams: teams.data ? toWelcomeTeams(teams.data) : null,
    people: members.data
      ? toWelcomePeople(members.data, user?.id, invitedBy)
      : null,
  };
}
