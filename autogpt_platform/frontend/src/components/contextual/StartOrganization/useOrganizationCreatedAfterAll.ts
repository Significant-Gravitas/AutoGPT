import { useState } from "react";

import { useOrgTeamStore } from "@/services/org-team/store";
import { rereadOrganizations } from "@/services/org-team/useEnterJoinedOrganization";

/**
 * Finds the organization the plan started with while this form was open: the
 * answer to creating it got lost, or another tab was quicker. It is the one
 * whose plan covers the person; someone with a plan of their own is covered by
 * none, and has one of the same name by now.
 */
export function useOrganizationCreatedAfterAll() {
  const [idsBefore] = useState(() =>
    useOrgTeamStore.getState().orgs.map(({ id }) => id),
  );

  async function findCreated(name: string, coveringOrgID: string | null) {
    await rereadOrganizations();
    if (coveringOrgID && !idsBefore.includes(coveringOrgID)) {
      return coveringOrgID;
    }
    const created = useOrgTeamStore
      .getState()
      .orgs.find(
        (org) =>
          !org.isPersonal && org.name === name && !idsBefore.includes(org.id),
      );
    return created?.id ?? null;
  }

  return { findCreated };
}
