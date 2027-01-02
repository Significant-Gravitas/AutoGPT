"use client";

import { useState } from "react";

import { usePatchV2UpdateWorkspaceMemberRole } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";

import { firstName } from "../../../../../people";
import { useRefreshTeams } from "../../../../../useRefreshTeams";

interface Args {
  orgID: string;
  team: TeamResponse;
  member: TeamMemberResponse;
  onClose: () => void;
}

export function usePersonPanel({ orgID, team, member, onClose }: Args) {
  const [isAdmin, setIsAdmin] = useState(member.is_admin);
  const refreshTeams = useRefreshTeams(orgID);
  const { mutateAsync: updateRole, isPending: isSaving } =
    usePatchV2UpdateWorkspaceMemberRole({
      mutation: {
        onError: (error) => {
          toast({
            title: "Failed to update role",
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive",
          });
        },
      },
      request: getTenantRequestInit(orgID, null),
    });

  async function save() {
    try {
      await updateRole({
        orgId: orgID,
        wsId: team.id,
        uid: member.user_id,
        data: { is_admin: isAdmin },
      });
    } catch {
      // onError has told them; the panel stays open to try again.
      return;
    }
    toast({
      title: `${firstName(member)} is now a ${isAdmin ? "team admin" : "member"}`,
      variant: "success",
    });
    onClose();
    await refreshTeams(team.id);
  }

  return {
    isAdmin,
    setIsAdmin,
    isChanged: isAdmin !== member.is_admin,
    isSaving,
    save,
  };
}
