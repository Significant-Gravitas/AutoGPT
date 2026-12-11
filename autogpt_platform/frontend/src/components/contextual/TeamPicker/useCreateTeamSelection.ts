import { useOrgTeamStore } from "@/services/org-team/store";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useEffect, useState } from "react";
import {
  getLastUsedTeam,
  getTenantRequestInit,
  isTeamOrgActive,
  setLastUsedTeam,
} from "./helpers";

// The team a create surface puts new work in. In a team organization it starts
// from the surface's last-used team (the organization's home if never used)
// and remembers each change. Elsewhere there is no team to pick: the work goes
// to the personal organization's default team when organizations are off, and
// to the organization's home when they are on.
//
// The store holds the active organization's teams only, so a surface creating
// in another organization (a builder link scoped to one) offers no teams and
// puts the work in that organization's home.
export function useCreateTeamSelection(
  surfaceKey: string,
  destinationOrgId?: string | null,
) {
  const enabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const teams = useOrgTeamStore((s) => s.teams);
  const isLoaded = useOrgTeamStore((s) => s.isLoaded);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const orgId = destinationOrgId || activeOrgID;
  const picksTeam = enabled && isTeamOrg && orgId === activeOrgID;
  const [selection, setSelection] = useState(() => ({
    orgId: activeOrgID,
    teamId: activeOrgID ? getLastUsedTeam(activeOrgID, surfaceKey) : null,
  }));
  const orgTeams = teams.filter((team) => team.orgId === activeOrgID);
  const isReady = isLoaded && activeOrgID !== null;
  const chosenTeamId = chosenTeam({
    selection,
    activeOrgID,
    isLoaded,
    surfaceKey,
  });
  // A team the person left, or that went away, reads as the organization's
  // home once the teams have loaded.
  const isStale =
    isLoaded &&
    chosenTeamId !== null &&
    !orgTeams.some((team) => team.id === chosenTeamId);
  const unpickedTeamId =
    enabled || orgId !== activeOrgID
      ? null
      : (orgTeams.find((team) => team.isDefault)?.id ?? null);
  const teamId = picksTeam ? (isStale ? null : chosenTeamId) : unpickedTeamId;

  // A stale remembered team is cleared from storage, so a remount doesn't
  // restore it.
  useEffect(() => {
    if (picksTeam && isStale && activeOrgID) {
      setLastUsedTeam(activeOrgID, surfaceKey, null);
    }
  }, [picksTeam, isStale, activeOrgID, surfaceKey]);

  // After an organization switch, settle on the new organization's
  // remembered team once its teams have loaded, so storage isn't read again
  // on every render. Set while rendering, as React advises for state that
  // follows an input, so the stale selection never commits.
  if (isLoaded && activeOrgID && selection.orgId !== activeOrgID) {
    setSelection({
      orgId: activeOrgID,
      teamId: getLastUsedTeam(activeOrgID, surfaceKey),
    });
  }

  function setTeamId(next: string | null) {
    if (!picksTeam) return;
    setSelection({ orgId: activeOrgID, teamId: next });
    if (activeOrgID) setLastUsedTeam(activeOrgID, surfaceKey, next);
  }

  return {
    teamId,
    setTeamId,
    hasTeams: picksTeam && orgTeams.length > 0,
    isReady,
    teamRequestInit: getTenantRequestInit(orgId, teamId, isReady),
  };
}

interface ChosenTeamArgs {
  selection: { orgId: string | null; teamId: string | null };
  activeOrgID: string | null;
  isLoaded: boolean;
  surfaceKey: string;
}

// The team picked for the active organization. After a switch it is that
// organization's last-used team for the surface, once its teams have loaded,
// so the previous organization's team is never shown in between.
function chosenTeam({
  selection,
  activeOrgID,
  isLoaded,
  surfaceKey,
}: ChosenTeamArgs): string | null {
  if (selection.orgId === activeOrgID) return selection.teamId;
  if (!isLoaded || !activeOrgID) return null;
  return getLastUsedTeam(activeOrgID, surfaceKey);
}
