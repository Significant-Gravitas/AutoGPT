import {
  useGetV2ListOrganizationMembers,
  useGetV2ListWorkspaceMembers,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { whoManages } from "@/services/experts/team-managers";

import { describeArrival } from "../../helpers";

interface Args {
  expert: TeamExpert;
  team: TeamResponse;
  canManage: boolean;
}

/** The Overview's grey line: who brought the expert, for people who manage it;
 *  who to ask, for everybody else. Null until the names have loaded; without
 *  them the first still says when, and the second has nothing to say. */
export function useOverviewLine({ expert, team, canManage }: Args) {
  const { user } = useAuth();
  const userID = user?.id ?? null;
  const isByReader = userID !== null && expert.created_by_user_id === userID;
  const orgMembers = useGetV2ListOrganizationMembers(expert.organization_id, {
    query: { enabled: canManage && !isByReader, select: okData },
  });
  const teamMembers = useGetV2ListWorkspaceMembers(
    expert.organization_id,
    team.id,
    { query: { enabled: !canManage, select: okData } },
  );

  function getLine() {
    if (!canManage) {
      return teamMembers.data ? whoManages(team, teamMembers.data) : null;
    }
    if (!isByReader && orgMembers.isPending) return null;
    return describeArrival({ expert, userID, members: orgMembers.data ?? [] });
  }

  return {
    line: getLine(),
    hasFailed: !canManage && teamMembers.isError && !teamMembers.data,
    retry: () => void teamMembers.refetch(),
  };
}
