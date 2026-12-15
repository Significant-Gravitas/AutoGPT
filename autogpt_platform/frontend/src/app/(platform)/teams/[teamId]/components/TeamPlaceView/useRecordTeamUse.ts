"use client";

import { useEffect, useRef } from "react";

import { usePostV2RecordWorkspaceUse } from "@/app/api/__generated__/endpoints/orgs/orgs";

interface Args {
  orgID: string;
  teamID: string;
  isMember: boolean;
}

/**
 * Tells the server a member opened their team's place, once per visit, which
 * orders their teams in the sidebar. Never for a team they aren't in: the
 * server would refuse it, and looking at a team isn't using it. A failure is
 * left alone, since nothing on the page depends on it.
 */
export function useRecordTeamUse({ orgID, teamID, isMember }: Args) {
  const { mutate: recordUse } = usePostV2RecordWorkspaceUse();
  const recorded = useRef<string | null>(null);

  useEffect(() => {
    if (!isMember) return;
    const visit = `${orgID}:${teamID}`;
    if (recorded.current === visit) return;
    recorded.current = visit;
    recordUse({ orgId: orgID, wsId: teamID });
  }, [isMember, orgID, teamID, recordUse]);
}
