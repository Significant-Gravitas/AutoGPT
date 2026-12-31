import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";

/** Where a new chat or a new workflow opens, once the team is the one new
 *  work goes to, until another is picked. */
export function newChatInTeam(
  orgID: string,
  teamID: string,
  expertID: string | null,
) {
  setLastUsedTeam(orgID, teamID);
  return expertID
    ? `/home?expertId=${encodeURIComponent(expertID)}&new=1`
    : "/home";
}

export function newWorkflowInTeam(orgID: string, teamID: string) {
  setLastUsedTeam(orgID, teamID);
  return "/build";
}
