import { useOrgTeamStore } from "@/services/org-team/store";
import { useAskForOwnPlace } from "./useAskForOwnPlace";
import { useOrganizationPlaces } from "./useOrganizationPlaces";

/** Where the person is, for a page that isn't the same in their own place. */
export function usePlaceNow() {
  const { active, isInOwnPlace, isOwnPlaceMissing, listState } =
    useOrganizationPlaces();
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  useAskForOwnPlace();

  if (!isLoaded || (isOwnPlaceMissing && active?.isPersonal)) return "loading";
  if (listState !== "ready") return "failed";
  return isInOwnPlace ? "own" : "organization";
}
