import { useOrgTeamStore } from "@/services/org-team/store";
import { useAskForOwnPlace } from "./useAskForOwnPlace";
import { useOrganizationPlaces } from "./useOrganizationPlaces";

/** Where the person is, for a page that isn't the same in their own place. */
export function usePlaceNow() {
  const { active, isInOwnPlace, isOwnPlaceMissing, listState } =
    useOrganizationPlaces();
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const hasLookupFailed = useOrgTeamStore((state) => state.personalOrgFailed);
  useAskForOwnPlace();

  if (!isLoaded) return "loading";
  if (isOwnPlaceMissing && active?.isPersonal) {
    return hasLookupFailed ? "failed" : "loading";
  }
  if (listState !== "ready") return "failed";
  return isInOwnPlace ? "own" : "organization";
}
