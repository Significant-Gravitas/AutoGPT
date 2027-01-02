import { createContext, useCallback, useContext } from "react";

import {
  ORG_HEADER_NAME,
  TEAM_HEADER_NAME,
  pinToOpenOrg,
} from "@/services/org-team/headers";

/** The organization that the connections inside are of, where it isn't the one
 *  that is open: a link can name another's workflow. Null for the open one. */
export const ConnectionsOrgContext = createContext<string | null>(null);

/** Where the connections inside are, for a client that takes a place. */
export function useConnectionsPlace() {
  const organizationId = useContext(ConnectionsOrgContext);
  return organizationId ? { organizationId, teamId: null } : undefined;
}

/** What `pinToOpenOrg` does, for a request about the connections inside: it
 *  goes to the organization they are of. */
export function usePinToConnectionsOrg() {
  const orgID = useContext(ConnectionsOrgContext);
  // The same function for the same organization, for callers with dependencies.
  return useCallback(
    (request?: RequestInit) => {
      if (!orgID) return pinToOpenOrg(request);
      const headers = new Headers({
        [ORG_HEADER_NAME]: orgID,
        [TEAM_HEADER_NAME]: "",
      });
      // What a request names itself wins, in whatever case it is written.
      new Headers(request?.headers).forEach((value, name) =>
        headers.set(name, value),
      );
      return pinToOpenOrg({ ...request, headers });
    },
    [orgID],
  );
}
