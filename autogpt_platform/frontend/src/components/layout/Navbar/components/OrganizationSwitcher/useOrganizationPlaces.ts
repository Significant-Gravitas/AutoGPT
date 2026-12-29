import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { type Org, useOrgTeamStore } from "@/services/org-team/store";

/**
 * The places an account can work in: its organizations and the person's own.
 * `isAlone` is a person in no organization, or an account organizations are
 * off for: nothing about organizations shows for them.
 */
export function useOrganizationPlaces() {
  const isEnabled = useGetFlag(Flag.SHOW_ORG_SETTINGS) === true;
  const orgs = useOrgTeamStore((state) => state.orgs);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const personalOrgID = useOrgTeamStore((state) => state.personalOrgID);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);

  const organizations = orgs.filter((org) => !org.isPersonal);
  return {
    isAlone: !isEnabled || (orgs.length > 0 && organizations.length === 0),
    organizations,
    ownPlace: findOwnPlace(orgs, personalOrgID),
    active: orgs.find((org) => org.id === activeOrgID) ?? null,
    listState: orgs.length > 0 ? "ready" : isLoaded ? "failed" : "loading",
  } as const;
}

// The server's answer, else the first listed: the list is in the order the
// person came into each, and their own was made with their account.
function findOwnPlace(orgs: Org[], personalOrgID: string | null) {
  return (
    orgs.find((org) => org.id === personalOrgID) ??
    orgs.find((org) => org.isPersonal) ??
    null
  );
}
