import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { type Org, useOrgTeamStore } from "@/services/org-team/store";

/**
 * The places an account can work in: the person's own, which is a personal
 * organization, and every other organization. `isAlone` is a person known to
 * be in no other, or an account organizations are off for: nothing about
 * organizations shows for them.
 */
export function useOrganizationPlaces() {
  const isOn = useGetFlag(Flag.SHOW_ORG_SETTINGS) === true;
  const orgs = useOrgTeamStore((state) => state.orgs);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const personalOrgID = useOrgTeamStore((state) => state.personalOrgID);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);

  const ownPlaceID = personalOrgID ?? findOnlyPersonal(orgs);

  // Until it is known whose the personal ones are, none is anybody's.
  function isOther(org: Org) {
    return ownPlaceID === null ? !org.isPersonal : org.id !== ownPlaceID;
  }

  const organizations = orgs.filter(isOther);
  const active = orgs.find((org) => org.id === activeOrgID) ?? null;
  const isAlone =
    !isOn ||
    (orgs.length > 0 && ownPlaceID !== null && organizations.length === 0);
  const listState =
    orgs.length > 0 ? "ready" : isLoaded ? "failed" : "loading";
  return {
    isOn,
    isAlone,
    organizations,
    ownPlace: orgs.find((org) => org.id === ownPlaceID) ?? null,
    active,
    isInOrganization: !isAlone && active !== null && isOther(active),
    // With no organization open, requests name none, and the server answers
    // them from the person's own place.
    isInOwnPlace: active
      ? active.id === ownPlaceID
      : isLoaded && activeOrgID === null,
    isOwnPlaceMissing: orgs.length > 0 && ownPlaceID === null,
    listState,
    // The row that starts an organization, with a plan that waits say, comes
    // with the list of places. The dot speaks of the plan only then.
    hasStartRow: listState === "ready",
  } as const;
}

// The person is in every organization listed, so a personal one with a single
// member is theirs. Of any other, only the server can say whose it is.
function findOnlyPersonal(orgs: Org[]) {
  const personal = orgs.filter((org) => org.isPersonal);
  return personal.length === 1 && personal[0].memberCount === 1
    ? personal[0].id
    : null;
}
