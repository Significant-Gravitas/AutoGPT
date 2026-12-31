import { useEffect, useState } from "react";

import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { isTeamOrgActive, useOrgTeamStore } from "@/services/org-team/store";

import {
  getLastUsedTeam,
  getTenantRequestInit,
  onTeamRemembered,
  setLastUsedTeam,
  type TeamMemory,
} from "./helpers";
import { getTeamNoteKey, noteTeamLeft, noteTeamName } from "./leftTeam";
import { useOtherOrgGeneral } from "./useOtherOrgGeneral";
import { useTeamsFailed } from "./useTeamsFailed";

interface Selection {
  orgId: string | null;
  teamId: string | null;
}

// The team a create surface puts new work in. In a team organization it is the
// one last picked on any of them, and a change here changes it for all. It is
// General, the team everyone is in, if none was picked or the picked one is
// gone. The organization's own place is only ever this surface's explicit
// pick, for this once: nothing remembers it, and nothing falls back to it.
//
// Elsewhere there is no team to pick: the work goes to the personal
// organization's default team when organizations are off, and to the
// organization's home when they are on.
//
// `destinationOrgId` is where the work goes if that may not be the open
// organization, such as a builder link's; null is the person's own. The store
// holds the open organization's teams only, so in another one a surface
// offers no teams and puts the work in its General.
//
// `startTeamId` is where this surface starts, whatever was picked last, such as
// the team whose page it is on. Nothing remembers it before it is used.
//
// Not ready means that nothing may be made: the teams are still loading, or,
// with `teamsFailed`, could not be. Then the picked team can't be told from
// one the person has left.
export function useCreateTeamSelection(
  destinationOrgId?: string | null,
  memory: TeamMemory = "new-work",
  startTeamId: string | null = null,
) {
  const enabled = useGetFlag(Flag.SHOW_ORG_SETTINGS);
  const activeOrgID = useOrgTeamStore((s) => s.activeOrgID);
  const teams = useOrgTeamStore((s) => s.teams);
  const isLoaded = useOrgTeamStore((s) => s.isLoaded);
  const viewerId = useAuthStore((s) => s.user?.id);
  const noteKey = getTeamNoteKey(viewerId, activeOrgID);
  const isTeamOrg = useOrgTeamStore(isTeamOrgActive);
  const retryOpenOrg = useOrgTeamStore((s) => s.retryTeams);
  const orgId = destinationOrgId === undefined ? activeOrgID : destinationOrgId;
  const isPersonalOrg = useOrgTeamStore(
    (s) => orgId === null || s.orgs.some((o) => o.id === orgId && o.isPersonal),
  );
  const picksTeam = enabled && isTeamOrg && orgId === activeOrgID;
  const isOtherTeamOrg =
    enabled && isLoaded && orgId !== activeOrgID && !isPersonalOrg;
  const other = useOtherOrgGeneral(isOtherTeamOrg ? orgId : null);
  const [selection, setSelection] = useState<Selection>(() => ({
    orgId: activeOrgID,
    teamId:
      startTeamId ??
      (activeOrgID ? getLastUsedTeam(activeOrgID, memory) : null),
  }));
  // The organization whose own place this surface was told to use.
  const [companyWideIn, setCompanyWideIn] = useState<string | null>(null);
  const isCompanyWide = companyWideIn !== null && companyWideIn === activeOrgID;
  const orgTeams = teams.filter((team) => team.orgId === activeOrgID);
  const generalId = orgTeams.find((team) => team.isDefault)?.id ?? null;
  const openOrgFailed = useTeamsFailed() && picksTeam;
  const teamsFailed = isOtherTeamOrg ? other.hasFailed : openOrgFailed;
  const isReady =
    isLoaded &&
    activeOrgID !== null &&
    !teamsFailed &&
    (!isOtherTeamOrg || other.generalId !== null);
  // The team picked for the active organization. Between a switch and its
  // teams loading there is none, so the previous organization's never shows.
  const chosenTeamId =
    selection.orgId === activeOrgID ? selection.teamId : null;
  const chosenTeamName =
    orgTeams.find((team) => team.id === chosenTeamId)?.name ?? null;
  // A team the person left, or that went away.
  const isStale =
    isLoaded &&
    !openOrgFailed &&
    chosenTeamId !== null &&
    !orgTeams.some((team) => team.id === chosenTeamId);

  function resolveTeamId() {
    if (isOtherTeamOrg) return other.generalId;
    if (!picksTeam) {
      return enabled || orgId !== activeOrgID ? null : generalId;
    }
    if (openOrgFailed || isCompanyWide) return null;
    return isStale || chosenTeamId === null ? generalId : chosenTeamId;
  }
  const teamId = resolveTeamId();

  useEffect(
    () =>
      onTeamRemembered(({ orgId: pickedIn, teamId: picked, memory: kind }) => {
        if (kind !== memory || pickedIn !== activeOrgID) return;
        setSelection({ orgId: pickedIn, teamId: picked });
      }),
    [memory, activeOrgID],
  );

  useEffect(() => {
    if (memory !== "new-work" || !picksTeam || !activeOrgID || !noteKey) return;
    if (chosenTeamId === null || chosenTeamName === null) return;
    // Another tab has picked a team since, and noted its name.
    if (getLastUsedTeam(activeOrgID) !== chosenTeamId) return;
    noteTeamName(noteKey, chosenTeamId, chosenTeamName);
  }, [memory, picksTeam, activeOrgID, noteKey, chosenTeamId, chosenTeamName]);

  // A stale remembered team is cleared from storage, so a remount doesn't
  // restore it: by the first of the page's forms, and not once another tab
  // has picked a team since.
  useEffect(() => {
    if (!picksTeam || !isStale || !activeOrgID || !chosenTeamId) return;
    if (getLastUsedTeam(activeOrgID, memory) !== chosenTeamId) return;
    if (memory === "new-work" && noteKey) noteTeamLeft(noteKey, chosenTeamId);
    setLastUsedTeam(activeOrgID, null, memory);
  }, [picksTeam, isStale, activeOrgID, noteKey, chosenTeamId, memory]);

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

  // Null is the organization's own place.
  function setTeamId(next: string | null) {
    if (!picksTeam || !activeOrgID) return;
    setCompanyWideIn(next === null ? activeOrgID : null);
    if (next !== null) setLastUsedTeam(activeOrgID, next, memory);
  }

  return {
    teamId,
    setTeamId,
    // For a surface that stays on the page after it has made something.
    forgetCompanyWide: () => setCompanyWideIn(null),
    hasTeams: picksTeam && orgTeams.length > 0,
    // The open organization's teams are on their way.
    isLoadingTeams: enabled && isTeamOrg && !isLoaded,
    teamsFailed,
    retryTeams: isOtherTeamOrg ? other.retry : retryOpenOrg,
    isReady,
    teamRequestInit: getTenantRequestInit(orgId, teamId, isReady),
  };
}
