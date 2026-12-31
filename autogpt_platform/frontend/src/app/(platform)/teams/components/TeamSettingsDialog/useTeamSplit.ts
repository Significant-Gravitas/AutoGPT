"use client";

import {
  useGetV2ListOrganizationMembers,
  useGetV2ListWorkspaceMembers,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

interface Args {
  orgID: string;
  team: TeamResponse;
}

/** Who is in a team, and who sees it only while it is open. The organization's
 *  owner and admins see every team, so those who aren't in it are in neither
 *  list. Undefined while they load, or when they can't be read. */
export function useTeamSplit({ orgID, team }: Args) {
  const { data: members } = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData },
  });
  const { data: everyone } = useGetV2ListOrganizationMembers(orgID, {
    query: { select: okData },
  });
  const inTeam = new Set(members?.map((member) => member.user_id));
  const outside =
    members &&
    everyone?.filter(
      (person) =>
        !inTeam.has(person.user_id) && !person.is_owner && !person.is_admin,
    );

  return { members, outside };
}
