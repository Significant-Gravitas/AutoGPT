import { refreshHangingFlags } from "./scoped-queries";
import { useOrgTeamStore } from "./store";

/** Asks again for what a page of an organization needs first: whether
 *  organizations are on for the account, and which ones it is in. */
export function useAskForOrganizations() {
  const retryLookup = useOrgTeamStore((state) => state.retryLookup);

  return function askAgain() {
    void refreshHangingFlags();
    retryLookup();
  };
}
