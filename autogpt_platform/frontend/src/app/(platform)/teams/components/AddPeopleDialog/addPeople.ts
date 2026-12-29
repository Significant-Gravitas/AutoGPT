import {
  getV2ListWorkspaceMembers,
  postV2AddMemberToWorkspace,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

interface Args {
  orgID: string;
  teamID: string;
  people: OrgMemberResponse[];
}

/** Adds people to a team one after another, and returns those it couldn't.
 *  Someone who got in meanwhile counts as added. */
export async function addPeople({ orgID, teamID, people }: Args) {
  const request = getTenantRequestInit(orgID, null);
  const failed: OrgMemberResponse[] = [];
  const conflicts: OrgMemberResponse[] = [];
  for (const person of people) {
    try {
      await postV2AddMemberToWorkspace(
        orgID,
        teamID,
        { user_id: person.user_id },
        request,
      );
    } catch (error) {
      const isConflict = error instanceof ApiError && error.status === 409;
      (isConflict ? conflicts : failed).push(person);
    }
  }
  if (!conflicts.length) return failed;
  // The server answers the same for a member and for someone who is just being
  // removed; only a member is in its list.
  try {
    const members = await getV2ListWorkspaceMembers(orgID, teamID, request);
    const inTeam =
      members.status === 200 ? members.data.map((each) => each.user_id) : [];
    const out = conflicts.filter((person) => !inTeam.includes(person.user_id));
    return [...failed, ...out];
  } catch {
    return [...failed, ...conflicts];
  }
}
