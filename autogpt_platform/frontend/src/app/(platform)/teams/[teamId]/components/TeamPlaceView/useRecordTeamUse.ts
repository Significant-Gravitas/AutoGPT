"use client";

import { useEffect, useRef } from "react";

import { markTeamUsed } from "@/services/org-team/team-use";

interface Args {
  orgID: string;
  teamID: string;
  isMember: boolean;
}

/**
 * A member opening their team's place uses it, once per visit: the sidebar
 * orders their teams by that. Never for a team they aren't in, since looking
 * at a team isn't using it.
 */
export function useRecordTeamUse({ orgID, teamID, isMember }: Args) {
  const recorded = useRef<string | null>(null);

  useEffect(() => {
    if (!isMember) return;
    const visit = `${orgID}:${teamID}`;
    if (recorded.current === visit) return;
    recorded.current = visit;
    markTeamUsed(orgID, teamID);
  }, [isMember, orgID, teamID]);
}
