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

// How the server refuses to remove a team's only admin. It doesn't name the
// team; any other refusal is shown as it is.
const ONLY_TEAM_ADMIN = /last admin/i;

interface Args {
  org: OrgResponse;
  member: OrgMemberResponse;
  onRemoved: () => void;
}

export function useRemoveMemberDialog({ org, member, onRemoved }: Args) {
  const queryClient = useQueryClient();
  const [isRemoving, setIsRemoving] = useState(false);
  const [isRemoved, setIsRemoved] = useState(false);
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
      const reason =
        error instanceof Error ? error.message : "Please try again.";
      setRefusal(reason);
      setIsRemoving(false);
      if (ONLY_TEAM_ADMIN.test(reason))
        setTeamsToHandOver(
          await findTeamsOnlyTheyAdmin(org.id, member.user_id),
        );
      return;
    }
    toast({ title: `Removed ${personName(member)}`, variant: "success" });
    setIsRemoved(true);
    onRemoved();
    void refreshPeople(queryClient, org.id);
  }

  return { isRemoving, isRemoved, refusal, teamsToHandOver, handleRemove };
}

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
