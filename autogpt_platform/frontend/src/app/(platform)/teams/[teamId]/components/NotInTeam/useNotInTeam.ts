"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";

import {
  getGetV2GetWorkspaceDetailsQueryKey,
  useGetV2ListWorkspaceMembers,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";

import { countLabel, isPrivate } from "../../../helpers";
import { useTeamRights } from "../../../useTeamRights";
import { countMembers } from "../../helpers";
import { whomToAsk } from "../TeamMembersTab/helpers";

interface Args {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  // When the team was read.
  readAt: number;
}

export function useNotInTeam({ orgID, orgName, team, readAt }: Args) {
  const { userID, ownerID, isOrgAdmin } = useTeamRights(orgID);
  const { data: members, dataUpdatedAt: membersReadAt } =
    useGetV2ListWorkspaceMembers(orgID, team.id, { query: { select: okData } });
  const queryClient = useQueryClient();
  // Somebody added them since the team was read: read it again, to open it. Of
  // two answers that differ, the later one counts.
  const isOpening =
    userID !== null &&
    membersReadAt > readAt &&
    !!members?.some((member) => member.user_id === userID);
  useEffect(() => {
    if (!isOpening) return;
    void queryClient.invalidateQueries({
      queryKey: getGetV2GetWorkspaceDetailsQueryKey(orgID, team.id),
    });
  }, [isOpening, queryClient, orgID, team.id]);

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
    isOpening,
    isLookingIn,
    isOrgAdmin,
    isOwner: userID !== null && userID === ownerID,
    askFor: members ? whomToAsk(members, orgName) : "a team admin",
    sharing: describeSharing(),
  };
}
