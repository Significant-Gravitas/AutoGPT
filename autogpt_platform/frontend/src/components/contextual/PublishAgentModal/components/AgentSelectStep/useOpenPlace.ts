import { useGetV2ListUserOrganizations } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { useAskForOwnPlace } from "@/components/layout/Navbar/components/OrganizationSwitcher/useAskForOwnPlace";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { normalizeOrg } from "@/services/org-team/normalize";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useEffect } from "react";

/**
 * Whose place is open: the person's own, or the organization `orgName` names.
 * One can be open that the list doesn't hold, such as one just joined: with
 * `isNeeded`, the list is asked for again. Until the server has said, it is
 * neither.
 */
export function useOpenPlace(isNeeded: boolean) {
  const { active, isInOwnPlace, isOwnPlaceMissing } = useOrganizationPlaces();
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const personalOrgID = useOrgTeamStore((state) => state.personalOrgID);
  const personalOrgFailed = useOrgTeamStore((state) => state.personalOrgFailed);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const setOrgs = useOrgTeamStore((state) => state.setOrgs);
  useAskForOwnPlace();

  const isOwn =
    isInOwnPlace || activeOrgID === null || activeOrgID === personalOrgID;
  const isUnlisted = !isOwn && active === null;
  // A personal one, and the server hasn't said whether it is theirs.
  const isOwnerUnknown =
    !isOwn && active !== null && active.isPersonal && isOwnPlaceMissing;

  const {
    data: listed,
    isFetching,
    isError,
  } = useGetV2ListUserOrganizations({
    query: {
      enabled: isNeeded && isLoaded && isUnlisted,
      staleTime: 0,
      select: (res) => okData(res)?.map(normalizeOrg),
    },
  });
  const isFound =
    !isFetching && listed?.some((org) => org.id === activeOrgID) === true;

  useEffect(() => {
    if (isUnlisted && isFound && listed) setOrgs(listed);
  }, [isUnlisted, isFound, listed, setOrgs]);

  const isListFailed =
    isUnlisted && !isFetching && (isError || (Boolean(listed) && !isFound));

  return {
    orgName: isOwn || active === null ? null : active.name,
    isUnknown: isUnlisted || isOwnerUnknown,
    hasFailed: isListFailed || (isOwnerUnknown && personalOrgFailed),
  };
}
