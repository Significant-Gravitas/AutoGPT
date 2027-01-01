import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { readRememberedPlace } from "./last-organization";
import { useOrgTeamStore } from "./store";

/**
 * Whether a balance may be asked for, and shown, as far as the place it belongs
 * to is known. A request sent before an organization opens is answered for the
 * person's own place, which in a company is the wrong balance.
 *
 * Before a place is open, both wait where a company was open last, and neither
 * where the person's own was. Where that isn't known, their own balance is asked
 * for, and shown once a place is open or organizations are known to be off.
 */
export function useOpeningWallet() {
  const isPlaceKnown = useOrgTeamStore(
    (state) => state.activeOrgID !== null || state.isLoaded,
  );
  const personalOrgID = useOrgTeamStore((state) => state.personalOrgID);
  const { enabled: areOrganizationsOn, ready } = useFlagStatus(
    Flag.SHOW_ORG_SETTINGS,
  );

  if (isPlaceKnown || (ready && !areOrganizationsOn)) {
    return { mayAsk: true, mayShow: true };
  }
  const place = readRememberedPlace(personalOrgID);
  return { mayAsk: place !== "company", mayShow: place === "own" };
}
