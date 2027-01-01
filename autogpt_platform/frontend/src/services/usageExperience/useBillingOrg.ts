import { useOrgTeamStore } from "@/services/org-team/store";

/**
 * The organization whose plan and billing count: `organizationId`, such as
 * the one a chat belongs to, the person's own personal one when it is null,
 * or the open one when it isn't given.
 */
export function useBillingOrg(organizationId?: string | null) {
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const personalOrgID = useOrgTeamStore((state) => state.personalOrgID);
  const id =
    organizationId === undefined
      ? activeOrgID
      : (organizationId ?? personalOrgID);
  const org = useOrgTeamStore((state) =>
    state.orgs.find((item) => item.id === id),
  );
  return {
    org,
    isTeamOrg: org !== undefined && !org.isPersonal,
    isOpen: id === activeOrgID,
    // Not by `isPersonal`: the list can hold somebody else's.
    isTheirOwn:
      organizationId === null || (id !== null && id === personalOrgID),
    // The personal one is wanted, and the server hasn't named it yet.
    isPersonalUnnamed: organizationId === null && personalOrgID === null,
  };
}
