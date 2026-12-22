"use client";

import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";

/**
 * Whether the team pages show: organizations on, and a company organization
 * open. A personal organization keeps everything in its one team, so it has
 * none. Waits for the flag and the workspace before it answers.
 */
export function useTeamPagesGate() {
  const { enabled, ready } = useFlagStatus(Flag.SHOW_ORG_SETTINGS);
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const orgID = useOrgTeamStore((state) => state.activeOrgID);
  const orgName = useOrgTeamStore(
    (state) =>
      state.orgs.find((org) => org.id === state.activeOrgID)?.name ?? "",
  );

  if (!ready) return { status: "loading" as const, orgID: "", orgName };
  if (!enabled) return { status: "hidden" as const, orgID: "", orgName };
  if (!isLoaded) return { status: "loading" as const, orgID: "", orgName };
  if (!isTeamOrg || !orgID) {
    return { status: "hidden" as const, orgID: "", orgName };
  }
  return { status: "shown" as const, orgID, orgName };
}
