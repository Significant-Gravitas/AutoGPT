"use client";

import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { useNowMinute } from "@/hooks/useNowMinute";

import { firstName } from "../../../../../people";
import { useTeamRights } from "../../../../../useTeamRights";
import { countMembers } from "../../../../helpers";
import { useTeamWorkflows } from "../../../../useTeamWorkflows";
import {
  FACES_SHOWN,
  WORKFLOWS_SHOWN,
  describeTeamAdmins,
  sortForFaces,
} from "../../helpers";

interface Args {
  orgID: string;
  orgName: string;
  team: TeamResponse;
}

export function useTeamBox({ orgID, orgName, team }: Args) {
  const now = useNowMinute();
  const { userID, canChange } = useTeamRights(orgID);
  const workflows = useTeamWorkflows({ orgID, teamID: team.id });
  const membersQuery = useGetV2ListWorkspaceMembers(orgID, team.id, {
    query: { select: okData },
  });
  const members = sortForFaces(membersQuery.data ?? []);
  const mayChange = canChange(team);

  function describeSharing() {
    if (team.is_default) {
      return `All ${countMembers(team.member_count)} of ${orgName} share these`;
    }
    if (team.member_count > 1) {
      return `Its ${countMembers(team.member_count)} share these`;
    }
    return team.is_team_admin ? "1 member. You're its team admin." : "1 member";
  }

  function describeMembers() {
    if (team.is_default) return `They come and go with ${orgName}`;
    const admins = describeTeamAdmins(members, userID);
    const admin = members.find((member) => member.is_admin);
    if (mayChange || !admins || !admin) return admins;
    return `${admins}. Ask ${firstName(admin)} to add someone.`;
  }

  return {
    now,
    mayChange,
    sharing: describeSharing(),
    workflows: workflows.workflows.slice(0, WORKFLOWS_SHOWN),
    workflowCount: workflows.total,
    isWorkflowsLoading: workflows.isLoading,
    isWorkflowsError: workflows.isError,
    refetchWorkflows: workflows.refetch,
    faces: members.slice(0, FACES_SHOWN),
    hiddenFaces: Math.max(members.length - FACES_SHOWN, 0),
    aboutMembers: describeMembers(),
    isMembersLoading: membersQuery.isLoading,
    isMembersError: membersQuery.isError,
    refetchMembers: membersQuery.refetch,
  };
}
