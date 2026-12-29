"use client";

import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

import { countLabel, isPrivate } from "../../../helpers";
import { useTeamRights } from "../../../useTeamRights";
import { countMembers } from "../../helpers";
import { whomToAsk } from "../TeamMembersTab/helpers";

interface Args {
  orgID: string;
  team: TeamResponse;
}

export function useNotInTeam({ orgID, team }: Args) {
  const { userID, ownerID } = useTeamRights(orgID);
  const { data: members } = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData },
  });
  const isLookingIn = isPrivate(team);
  const people = countMembers(team.member_count);
  const isOne = team.member_count === 1;

  function describeSharing() {
    if (!isLookingIn) {
      return `Its ${people} ${isOne ? "shares" : "share"} its workflows and experts`;
    }
    if (team.workflow_count == null) return people;
    return `${people} ${isOne ? "shares" : "share"} ${countLabel(team.workflow_count, "workflow")}`;
  }

  return {
    isLookingIn,
    isOwner: userID !== null && userID === ownerID,
    askFor: whomToAsk(members ?? []),
    sharing: describeSharing(),
  };
}
