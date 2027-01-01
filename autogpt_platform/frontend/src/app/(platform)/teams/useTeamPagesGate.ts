"use client";

import { usePlaceNow } from "@/components/layout/Navbar/components/OrganizationSwitcher/usePlaceNow";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";
import { useOrganizationsAnswer } from "@/services/org-team/useOrganizationsAnswer";

/**
 * What the team pages show: a company organization's teams, or in the
 * person's own place, which has none, where their teams are. "off" for an
 * account that organizations are switched off for, and "hidden" in somebody
 * else's personal organization. Waits for the flag and the workspace before
 * it answers.
 */
export function useTeamPagesGate() {
  const organizations = useOrganizationsAnswer();
  const place = usePlaceNow();
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const orgID = useOrgTeamStore((state) => state.activeOrgID);
  const orgName = useOrgTeamStore(
    (state) =>
      state.orgs.find((org) => org.id === state.activeOrgID)?.name ?? "",
  );

  if (organizations !== "on") return { status: organizations } as const;
  if (place !== "organization") return { status: place } as const;
  if (!isTeamOrg || !orgID) return { status: "hidden" } as const;
  return { status: "shown", orgID, orgName } as const;
}
