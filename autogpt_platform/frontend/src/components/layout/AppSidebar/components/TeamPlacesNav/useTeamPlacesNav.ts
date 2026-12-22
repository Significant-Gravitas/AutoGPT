"use client";

import { usePathname } from "next/navigation";

import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";

import { getActiveTeamRow, getTeamPlaces } from "./helpers";

export function useTeamPlacesNav() {
  const orgsOn = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const orgID = useOrgTeamStore((state) => state.activeOrgID);
  const teams = useOrgTeamStore((state) => state.teams);
  const listedTeamIDs = useOrgTeamStore((state) => state.listedTeamIDs);
  const pathname = usePathname();
  const isShown = orgsOn && isTeamOrg && orgID !== null;

  // Every team the All teams page lists for them: their own and the ones
  // they may look at. The settings page reads the same list.
  const visibleTeams = useGetV2ListWorkspaces(orgID ?? "", undefined, {
    query: { select: okData, enabled: isShown },
  });

  const places = getTeamPlaces(teams, listedTeamIDs);
  return {
    isShown,
    places,
    teamCount: visibleTeams.data?.length ?? null,
    activeRow: getActiveTeamRow(pathname, places),
  };
}
