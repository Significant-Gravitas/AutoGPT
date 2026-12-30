import { useEffect, useState } from "react";

import { useOrgTeamStore } from "@/services/org-team/store";
import { onTeamRemembered } from "./helpers";
import { forgetLeftTeam, getLeftTeam } from "./leftTeam";

/** The name of the team the person was in when they last picked one, while
 *  this form, which now goes to General, is the first to say they aren't. */
export function useLeftTeamName(isGoingToGeneral: boolean) {
  const orgId = useOrgTeamStore((state) => state.activeOrgID);
  const teams = useOrgTeamStore((state) => state.teams);
  const [left, setLeft] = useState(() => (orgId ? getLeftTeam(orgId) : null));

  useEffect(
    () =>
      onTeamRemembered((remembered) => {
        if (remembered.memory !== "new-work" || remembered.orgId !== orgId) {
          return;
        }
        setLeft(remembered.teamId === null ? getLeftTeam(orgId) : null);
      }),
    [orgId],
  );

  const isShown =
    isGoingToGeneral &&
    left !== null &&
    !teams.some((team) => team.id === left.id);
  useEffect(() => {
    if (isShown && orgId) forgetLeftTeam(orgId);
  }, [isShown, orgId]);

  return isShown ? left.name : null;
}
