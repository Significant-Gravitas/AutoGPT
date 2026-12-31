import { useEffect, useState } from "react";

import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useOrgTeamStore } from "@/services/org-team/store";
import { onTeamRemembered } from "./helpers";
import { forgetLeftTeam, getLeftTeam, getTeamNoteKey } from "./leftTeam";

function readLeftTeam(key: string | null) {
  return { key, left: key ? getLeftTeam(key) : null };
}

/** The name of the team the person was in when they last picked one, while
 *  this form, which now goes to General, is the first to say they aren't. */
export function useLeftTeamName(isGoingToGeneral: boolean) {
  const viewerId = useAuthStore((state) => state.user?.id);
  const orgId = useOrgTeamStore((state) => state.activeOrgID);
  const teams = useOrgTeamStore((state) => state.teams);
  const key = getTeamNoteKey(viewerId, orgId);
  const [read, setRead] = useState(() => readLeftTeam(key));
  const [wasGoingToGeneral, setWasGoingToGeneral] = useState(isGoingToGeneral);
  // The form can be there before the person or the organization is known, and
  // stays when another organization opens. By the time it goes to General,
  // another tab can have noted that the team was left.
  if (read.key !== key || wasGoingToGeneral !== isGoingToGeneral) {
    setWasGoingToGeneral(isGoingToGeneral);
    if (read.key !== key || isGoingToGeneral) setRead(readLeftTeam(key));
  }
  const { left } = read;

  useEffect(
    () =>
      onTeamRemembered((remembered) => {
        if (remembered.memory !== "new-work" || remembered.orgId !== orgId) {
          return;
        }
        setRead(
          remembered.teamId === null ? readLeftTeam(key) : { key, left: null },
        );
      }),
    [orgId, key],
  );

  const isShown =
    isGoingToGeneral &&
    left !== null &&
    !teams.some((team) => team.id === left.id);
  useEffect(() => {
    if (isShown && key) forgetLeftTeam(key);
  }, [isShown, key]);

  return isShown ? left.name : null;
}
