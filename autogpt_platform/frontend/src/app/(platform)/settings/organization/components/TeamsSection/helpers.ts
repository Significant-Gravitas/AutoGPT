import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

// Gates the Delete action on a team row. Deleting a team removes its
// connections without revoking them at the provider, so it stays hidden until
// that revoke exists; the delete hook, dialog and DELETE route stay in place.
export const SHOW_DELETE_TEAM = false;

// The server won't show this person the team's member list (403 or 404), as
// against failing to load it.
export function isRosterHiddenError(error: unknown): boolean {
  return (
    error instanceof ApiError && (error.status === 403 || error.status === 404)
  );
}

// Shown in place of a member list the caller may not read: a private team's
// list is for its members only.
export function rosterUnavailableHint(
  team: TeamResponse,
  isRosterHidden: boolean,
): string {
  if (!isRosterHidden) return "Couldn't load members.";
  return team.join_policy === "PRIVATE"
    ? "Private — ask a team admin to add you to see its members."
    : "Join this team to see its members.";
}
