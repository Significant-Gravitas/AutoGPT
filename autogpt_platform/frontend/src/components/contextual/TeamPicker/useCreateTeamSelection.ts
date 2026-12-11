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
// and remembers each change. Elsewhere it keeps the behaviour it had while
// teams were hidden: a personal organization's default team without
// organizations, its home with them.
export function useCreateTeamSelection(surfaceKey: string) {
  const enabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const teams = useOrgTeamStore((s) => s.teams);
  const isLoaded = useOrgTeamStore((s) => s.isLoaded);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const picksTeam = enabled && isTeamOrg;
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
  const unpickedTeamId = enabled
    ? null
    : (orgTeams.find((team) => team.isDefault)?.id ?? null);
  const teamId = picksTeam && !isStale ? chosenTeamId : unpickedTeamId;

  // ...and stops being remembered, so a remount can't bring it back.
  useEffect(() => {
    if (picksTeam && isStale && activeOrgID) {
      setLastUsedTeam(activeOrgID, surfaceKey, null);
    }
  }, [picksTeam, isStale, activeOrgID, surfaceKey]);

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
    teamRequestInit: getTenantRequestInit(activeOrgID, teamId, isReady),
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
