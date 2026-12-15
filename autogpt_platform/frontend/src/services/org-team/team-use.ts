import { postV2RecordWorkspaceUse } from "@/app/api/__generated__/endpoints/orgs/orgs";

import { useOrgTeamStore } from "./store";
import { isNewestTeam } from "./team-order";

/**
 * A member just used one of their teams in `orgID`. The server records it,
 * which orders their teams on every device, and this visit's sidebar lists
 * the team if it didn't. Nothing is sent when the store already has it as
 * their newest. Call it only for a team the person is in: the server refuses
 * any other, since looking at a team isn't using it. A failure is left alone,
 * as nothing waits on it.
 */
export function markTeamUsed(orgID: string, teamID: string) {
  const store = useOrgTeamStore.getState();
  // The team list may not have arrived yet; the server is told regardless.
  const team =
    store.activeOrgID === orgID
      ? store.teams.find((member) => member.id === teamID)
      : undefined;
  if (team && isNewestTeam(team, store.teams)) return;
  if (team) store.recordTeamUse(team.id, Date.now());
  void postV2RecordWorkspaceUse(orgID, teamID).catch(() => undefined);
}
