import {
  CreateSurface,
  setLastUsedTeam,
} from "@/components/contextual/TeamPicker/helpers";

/** Where a new chat or a new workflow opens, once the team is the one it goes
 *  to: Home's composer and the builder's save each start on the team they
 *  last used. */
export function newChatInTeam(
  orgID: string,
  teamID: string,
  expertID: string | null,
) {
  setLastUsedTeam(orgID, CreateSurface.Copilot, teamID);
  return expertID
    ? `/home?expertId=${encodeURIComponent(expertID)}&new=1`
    : "/home";
}

export function newWorkflowInTeam(orgID: string, teamID: string) {
  setLastUsedTeam(orgID, CreateSurface.BuilderSave, teamID);
  return "/build";
}
