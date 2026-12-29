"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import {
  getGetV2ListOrganizationMembersQueryKey,
  usePatchV2UpdateMemberRole,
  type getV2ListOrganizationMembersResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { toast } from "@/components/molecules/Toast/use-toast";

import {
  flagsToRole,
  getRole,
  roleToFlags,
  type OrgRole,
} from "../../../../OrgRoleSelect/roleAccess";
import { firstName, personName } from "../../../helpers";
import { refreshPeople } from "../../../../../refreshPeople";

interface Args {
  orgId: string;
  member: OrgMemberResponse;
  onRoleSaved: () => void;
}

export function useManagePerson({ orgId, member, onRoleSaved }: Args) {
  const queryClient = useQueryClient();
  const role = flagsToRole(member);
  const [chosen, setChosen] = useState<OrgRole>(role);
  const { mutateAsync: updateRole, isPending: isSaving } =
    usePatchV2UpdateMemberRole();

  async function handleSave() {
    try {
      await updateRole({
        orgId,
        uid: member.user_id,
        data: roleToFlags(chosen),
      });
    } catch (error) {
      toast({
        title: `Couldn't change ${firstName(member)}'s role`,
        description:
          error instanceof Error ? error.message : "Please try again.",
        variant: "destructive",
      });
      return;
    }
    await showSavedRole();
    toast({
      title: `${personName(member)} is now ${getRole(chosen).withArticle}`,
      variant: "success",
    });
    onRoleSaved();
    void refreshPeople(queryClient, orgId);
  }

  // Puts the saved role in the list the page reads, so the row keeps it while
  // the list is read again.
  async function showSavedRole() {
    const queryKey = getGetV2ListOrganizationMembersQueryKey(orgId);
    await queryClient.cancelQueries({ queryKey });
    queryClient.setQueryData<getV2ListOrganizationMembersResponse>(
      queryKey,
      (list) =>
        list?.status === 200
          ? {
              ...list,
              data: list.data.map((row) =>
                row.user_id === member.user_id
                  ? { ...row, ...roleToFlags(chosen) }
                  : row,
              ),
            }
          : list,
    );
  }

  return { role, chosen, isSaving, setChosen, handleSave };
}
