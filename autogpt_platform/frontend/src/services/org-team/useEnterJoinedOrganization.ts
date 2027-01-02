import { getV2ListUserOrganizations } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";

import { normalizeOrg } from "./normalize";
import { useOrgTeamStore } from "./store";
import { useOrganizationNavigation } from "./useOrganizationNavigation";

/**
 * Takes someone into an organization they just joined: the account menu's
 * list is read again, so it names the new one, then it becomes the active
 * organization and Home, or `path`, opens.
 */
export function useEnterJoinedOrganization() {
  const { openOrganization } = useOrganizationNavigation();

  async function enterJoinedOrganization(orgId: string, path?: string) {
    await rereadOrganizations();
    await openOrganization(orgId, path);
  }

  return { enterJoinedOrganization };
}

/** Reads the person's organizations again, for the account menu's list. Answers
 * whether they could be read. */
export async function rereadOrganizations() {
  try {
    const response = await getV2ListUserOrganizations();
    if (response.status !== 200) return false;
    const orgs = response.data as OrgResponse[];
    useOrgTeamStore.getState().setOrgs(orgs.map(normalizeOrg));
    return true;
  } catch {
    // The menu catches up on the next page load.
    return false;
  }
}
