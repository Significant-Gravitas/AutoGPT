import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { useEffect, useState } from "react";
import {
  getLastUsedTeam,
  getTenantRequestInit,
  onTeamRemembered,
  setLastUsedTeam,
  type TeamMemory,
} from "./helpers";
import { useTeamsFailed } from "./useTeamsFailed";

interface Selection {
  orgId: string | null;
  teamId: string | null;
}

// The team a create surface puts new work in. In a team organization it is the
// one last picked on any of them (the organization's home if none was), and a
// change here changes it for all. Elsewhere there is no team to pick: the work
// goes to the personal organization's default team when organizations are off,
// and to the organization's home when they are on.
//
// The store holds the active organization's teams only, so a surface creating
// in another organization (a builder link scoped to one) offers no teams and
// puts the work in that organization's home.
//
// Not ready means that nothing may be made: the teams are still loading, or,
// with `teamsFailed`, could not be. Then the picked team can't be told from
// one the person has left, and saving to the organization's home instead
// would show the work to everyone in it.
export function useCreateTeamSelection(
  destinationOrgId?: string | null,
  memory: TeamMemory = "new-work",
) {
  const enabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const teams = useOrgTeamStore((s) => s.teams);
  const isLoaded = useOrgTeamStore((s) => s.isLoaded);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const orgId = destinationOrgId || activeOrgID;
  const picksTeam = enabled && isTeamOrg && orgId === activeOrgID;
  const [selection, setSelection] = useState<Selection>(() => ({
    orgId: activeOrgID,
    teamId: activeOrgID ? getLastUsedTeam(activeOrgID, memory) : null,
  }));
  const orgTeams = teams.filter((team) => team.orgId === activeOrgID);
  // A remembered team is neither used nor forgotten meanwhile.
  const teamsFailed = useTeamsFailed() && picksTeam;
  const isReady = isLoaded && activeOrgID !== null && !teamsFailed;
  // The team picked for the active organization. Between a switch and its
  // teams loading there is none, so the previous organization's never shows.
  const chosenTeamId =
    selection.orgId === activeOrgID ? selection.teamId : null;
  // A team the person left, or that went away, reads as the organization's
  // home once the teams have loaded.
  const isStale =
    isLoaded &&
    !teamsFailed &&
    chosenTeamId !== null &&
    !orgTeams.some((team) => team.id === chosenTeamId);
  const unpickedTeamId =
    enabled || orgId !== activeOrgID
      ? null
      : (orgTeams.find((team) => team.isDefault)?.id ?? null);
  const teamId = picksTeam
    ? isStale || teamsFailed
      ? null
      : chosenTeamId
    : unpickedTeamId;

  useEffect(
    () =>
      onTeamRemembered(({ orgId: pickedIn, teamId: picked, memory: kind }) => {
        if (kind !== memory || pickedIn !== activeOrgID) return;
        setSelection({ orgId: pickedIn, teamId: picked });
      }),
    [memory, activeOrgID],
  );

  // A stale remembered team is cleared from storage, so a remount doesn't
  // restore it: by the first of the page's forms, and not once another tab
  // has picked a team since.
  useEffect(() => {
    if (!picksTeam || !isStale || !activeOrgID) return;
    if (getLastUsedTeam(activeOrgID, memory) !== chosenTeamId) return;
    setLastUsedTeam(activeOrgID, null, memory);
  }, [picksTeam, isStale, activeOrgID, chosenTeamId, memory]);

  // After an organization switch, settle on the new organization's
  // remembered team once its teams have loaded, so storage isn't read again
  // on every render. Set while rendering, as React advises for state that
  // follows an input, so the stale selection never commits.
  if (isLoaded && activeOrgID && selection.orgId !== activeOrgID) {
    setSelection({
      orgId: activeOrgID,
      teamId: getLastUsedTeam(activeOrgID, memory),
    });
  }

  function setTeamId(next: string | null) {
    if (picksTeam && activeOrgID) setLastUsedTeam(activeOrgID, next, memory);
  }

  return {
    teamId,
    setTeamId,
    hasTeams: picksTeam && orgTeams.length > 0,
    teamsFailed,
    isReady,
    teamRequestInit: getTenantRequestInit(orgId, teamId, isReady),
  };
}
