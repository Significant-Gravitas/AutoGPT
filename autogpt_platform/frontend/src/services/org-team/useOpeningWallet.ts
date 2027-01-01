import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { Key, storage } from "@/services/storage/local-storage";
import { useOrgTeamStore } from "./store";

/**
 * Whether a balance may be asked for, and shown, as far as the place it belongs
 * to is known. A request sent before an organization opens is answered for the
 * person's own place, which in a company is the wrong balance.
 *
 * Where a company was open last, both wait until a place is open. Where their
 * own place was, neither does. A browser that remembers nothing may still open
 * the company whose plan covers them: their own balance is asked for, and shown
 * once organizations are known to be off or a place is open.
 */
export function useOpeningWallet() {
  const isPlaceKnown = useOrgTeamStore(
    (state) => state.activeOrgID !== null || state.isLoaded,
  );
  const { enabled: areOrganizationsOn, ready } = useFlagStatus(
    Flag.SHOW_ORG_SETTINGS,
  );

  if (isPlaceKnown) return { mayAsk: true, mayShow: true };
  if (storage.get(Key.LAST_ORGANIZATION)) {
    return { mayAsk: false, mayShow: false };
  }
  return {
    mayAsk: true,
    mayShow:
      Boolean(storage.get(Key.ACTIVE_ORG)) || (ready && !areOrganizationsOn),
  };
}
