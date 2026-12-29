import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { type Org, useOrgTeamStore } from "@/services/org-team/store";

/**
 * The places an account can work in: the person's own, which is the personal
 * organization the server names as theirs, and every other organization.
 * `isAlone` is a person in no other, or an account organizations are off for:
 * nothing about organizations shows for them.
 */
export function useOrganizationPlaces() {
  const isEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS) === true;
  const orgs = useOrgTeamStore((state) => state.orgs);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const personalOrgID = useOrgTeamStore((state) => state.personalOrgID);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const retryLookup = useOrgTeamStore((state) => state.retryLookup);

  // The list can hold somebody else's personal organization. Until the server
  // has said which one is the person's, none of them is listed as anything.
  function isOther(org: Org) {
    return personalOrgID === null ? !org.isPersonal : org.id !== personalOrgID;
  }

  // The server can fail to name the person's own place, which is then missing.
  function askForOwnPlace() {
    if (isEnabled && orgs.length > 0 && personalOrgID === null) retryLookup();
  }

  const organizations = orgs.filter(isOther);
  const active = orgs.find((org) => org.id === activeOrgID) ?? null;
  const isAlone = !isEnabled || (orgs.length > 0 && organizations.length === 0);
  return {
    isAlone,
    organizations,
    ownPlace: orgs.find((org) => org.id === personalOrgID) ?? null,
    active,
    isInOrganization: !isAlone && active !== null && isOther(active),
    // With no organization open, requests name none, and the server answers
    // them from the person's own place.
    isInOwnPlace: active
      ? active.id === personalOrgID
      : isLoaded && activeOrgID === null,
    askForOwnPlace,
    listState: orgs.length > 0 ? "ready" : isLoaded ? "failed" : "loading",
  } as const;
}
