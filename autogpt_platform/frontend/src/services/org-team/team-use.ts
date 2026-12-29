import { postV2RecordWorkspaceUse } from "@/app/api/__generated__/endpoints/orgs/orgs";

import { useOrgTeamStore } from "./store";

/**
 * A member just used one of their teams in `orgID`. The server records it,
 * which orders their teams on every device, and this visit's sidebar lists
 * the team if it didn't. The server is told every time, except when this
 * page load last told it about the same team in the open organization. Call
 * it only for a team the person is in: the server refuses any other, since
 * looking at a team isn't using it. If the server doesn't record a use, the
 * next use of that team tells it again; nothing else waits on it.
 */
export function markTeamUsed(orgID: string, teamID: string) {
  const store = useOrgTeamStore.getState();
  if (store.activeOrgID === orgID) {
    // The team list may not have arrived yet; the server is told regardless.
    store.recordTeamUse(teamID, Date.now());
    if (store.lastSentTeamUse === teamID) return;
    store.noteTeamUseSent(teamID);
  }
  void postV2RecordWorkspaceUse(orgID, teamID).catch(() =>
    useOrgTeamStore.getState().forgetTeamUseSent(teamID),
  );
}
