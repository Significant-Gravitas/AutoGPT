"use client";

import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

type LeaveState = "loading" | "general" | "only-one" | "only-admin" | "free";

interface Args {
  orgID: string;
  team: TeamResponse;
}

/** Whether a member can leave their team, as the server decides it: nobody
 *  leaves General, and a team keeps at least one team admin. */
export function useLeaveState({ orgID, team }: Args) {
  const { data: members, isLoading } = useGetV2ListWorkspaceMembers(
    orgID,
    team.id,
    {
      query: {
        select: okData,
        // Only a team admin may have to stay for somebody else's sake.
        enabled: team.is_team_admin && !team.is_default,
      },
    },
  );

  function readState(): LeaveState {
    if (team.is_default) return "general";
    if (!team.is_team_admin) return "free";
    if (isLoading) return "loading";
    // Unread members: the server still refuses its only team admin.
    if (!members) return "free";
    if (members.length === 1) return "only-one";
    return members.filter((member) => member.is_admin).length === 1
      ? "only-admin"
      : "free";
  }

  return {
    state: readState(),
    members: members ?? [],
    isAlone: (members?.length ?? team.member_count) === 1,
  };
}
