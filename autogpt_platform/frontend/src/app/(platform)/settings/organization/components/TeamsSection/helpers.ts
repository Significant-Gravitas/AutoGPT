import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

// Gates the Delete action on a team row. Deleting a team removes its
// connections without revoking them at the provider, so it stays hidden until
// that revoke exists; the delete hook, dialog and DELETE route stay in place.
export const SHOW_DELETE_TEAM = false;

// Shown in place of a member list the caller may not read: a private team's
// list is for its members only.
export function rosterUnavailableHint(
  team: TeamResponse,
  isForbidden: boolean,
): string {
  if (!isForbidden) return "Couldn't load members.";
  return team.join_policy === "PRIVATE"
    ? "Private — ask a team admin to add you to see its members."
    : "Join this team to see its members.";
}
