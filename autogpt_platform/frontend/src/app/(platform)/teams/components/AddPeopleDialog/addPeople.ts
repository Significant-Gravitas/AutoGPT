import { postV2AddMemberToWorkspace } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

interface Args {
  orgID: string;
  teamID: string;
  people: OrgMemberResponse[];
}

/** Adds people to a team one after another, and returns those it couldn't.
 *  Someone who is in it already counts as added. */
export async function addPeople({ orgID, teamID, people }: Args) {
  const failed: OrgMemberResponse[] = [];
  for (const person of people) {
    try {
      await postV2AddMemberToWorkspace(
        orgID,
        teamID,
        { user_id: person.user_id },
        getTenantRequestInit(orgID, null),
      );
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 409)) {
        failed.push(person);
      }
    }
  }
  return failed;
}
