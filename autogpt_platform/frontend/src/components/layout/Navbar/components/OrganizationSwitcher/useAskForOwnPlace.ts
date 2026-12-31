import { useOrgTeamStore } from "@/services/org-team/store";
import { useEffect } from "react";
import { useOrganizationPlaces } from "./useOrganizationPlaces";

/** Asks the server which personal organization is the person's own, for a page
 *  that shows their places while the list alone can't say. */
export function useAskForOwnPlace() {
  const { isOwnPlaceMissing } = useOrganizationPlaces();
  const missPersonalOrg = useOrgTeamStore((state) => state.missPersonalOrg);

  useEffect(() => {
    if (isOwnPlaceMissing) missPersonalOrg();
  }, [isOwnPlaceMissing, missPersonalOrg]);
}
