import { useEffect } from "react";

import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrganizationPlaces } from "./useOrganizationPlaces";

/** Where the person is, for a page that isn't the same in their own place.
 *  Which place is theirs is asked of the server when the list can't say. */
export function usePlaceNow() {
  const { active, isInOwnPlace, isOwnPlaceMissing, listState } =
    useOrganizationPlaces();
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const missPersonalOrg = useOrgTeamStore((state) => state.missPersonalOrg);
  const isUnknown = isOwnPlaceMissing && active?.isPersonal === true;

  useEffect(() => {
    if (isUnknown) missPersonalOrg();
  }, [isUnknown, missPersonalOrg]);

  if (!isLoaded || isUnknown) return "loading";
  if (listState !== "ready") return "failed";
  return isInOwnPlace ? "own" : "organization";
}
