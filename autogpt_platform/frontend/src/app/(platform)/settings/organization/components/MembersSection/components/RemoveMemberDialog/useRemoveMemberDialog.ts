"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import {
  getV2ListWorkspaces,
  useDeleteV2RemoveMemberFromOrganization,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";

import { personName } from "../../helpers";
import { refreshPeople } from "../../../../refreshPeople";

interface Args {
  org: OrgResponse;
  member: OrgMemberResponse;
  onRemoved: () => void;
}

export function useRemoveMemberDialog({ org, member, onRemoved }: Args) {
  const queryClient = useQueryClient();
  const [isRemoving, setIsRemoving] = useState(false);
  const [refusal, setRefusal] = useState<string | null>(null);
  const [teamsToHandOver, setTeamsToHandOver] = useState<TeamResponse[]>([]);
  const { mutateAsync: removeMember } =
    useDeleteV2RemoveMemberFromOrganization();

  async function handleRemove() {
    setIsRemoving(true);
    setRefusal(null);
    try {
      await removeMember({ orgId: org.id, uid: member.user_id });
    } catch (error) {
      setTeamsToHandOver(await findTeamsOnlyTheyAdmin(org.id, member.user_id));
      setRefusal(error instanceof Error ? error.message : "Please try again.");
      setIsRemoving(false);
      return;
    }
    toast({ title: `Removed ${personName(member)}`, variant: "success" });
    onRemoved();
    void refreshPeople(queryClient, org.id);
  }

  return { isRemoving, refusal, teamsToHandOver, handleRemove };
}

// The server refuses to remove a team's only admin without naming the team.
// General is left out: its admins are the organization's.
async function findTeamsOnlyTheyAdmin(orgId: string, userId: string) {
  try {
    const response = await getV2ListWorkspaces(orgId, { detail: "full" });
    if (response.status !== 200) return [];
    return response.data.filter(
      (team) =>
        !team.is_default &&
        team.admins?.length === 1 &&
        team.admins[0].user_id === userId,
    );
  } catch {
    return [];
  }
}
