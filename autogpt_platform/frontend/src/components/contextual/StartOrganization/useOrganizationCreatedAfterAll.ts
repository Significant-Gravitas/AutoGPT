import { useRef } from "react";

import { useOrgTeamStore } from "@/services/org-team/store";
import { rereadOrganizations } from "@/services/org-team/useEnterJoinedOrganization";

import type { PlanAnswer } from "./useReadPlanAgain";

/**
 * Finds the organization the plan started with though this form wasn't told:
 * the answer to creating it got lost, or another tab was quicker. It is the one
 * whose plan covers the person now; someone with a plan of their own is covered
 * by none, and has one of the same name by now.
 */
export function useOrganizationCreatedAfterAll() {
  /** The ones there were before anything was sent, null when that couldn't be
   * read: then none can be told to be new. */
  const idsBefore = useRef<string[] | null>(undefined);

  async function noteOrganizations() {
    if (idsBefore.current !== undefined) return;
    // The app may still be loading them. Nobody is without one.
    const isKnown = listIDs().length > 0 || (await rereadOrganizations());
    idsBefore.current = isKnown ? listIDs() : null;
  }

  /** Its id, null when there is none, undefined when that can't be told. */
  async function findCreated(
    name: string,
    { coveringOrgID, isCoverNew }: PlanAnswer,
  ) {
    const isRead = await rereadOrganizations();
    const before = idsBefore.current;
    const isNew = (id: string) => !!before && !before.includes(id);
    if (coveringOrgID && (isCoverNew || isNew(coveringOrgID))) {
      return coveringOrgID;
    }
    if (!isRead || !before) return undefined;
    const created = useOrgTeamStore
      .getState()
      .orgs.find(
        (org) => !org.isPersonal && org.name === name && isNew(org.id),
      );
    return created?.id ?? null;
  }

  return { noteOrganizations, findCreated };
}

function listIDs() {
  return useOrgTeamStore.getState().orgs.map(({ id }) => id);
}
