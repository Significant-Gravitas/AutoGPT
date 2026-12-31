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
} from "../../../../../roleAccess";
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
  // Null until one is picked: the role can change elsewhere meanwhile.
  const [picked, setPicked] = useState<OrgRole | null>(null);
  const chosen = picked ?? role;
  const name = personName(member);
  // These run even if the panel was closed meanwhile.
  const { mutate: updateRole, isPending: isSaving } =
    usePatchV2UpdateMemberRole({
      mutation: {
        // One change of a person's role after the other, so that the list ends
        // on the last one.
        scope: { id: `role-${member.user_id}` },
        onSuccess: async (_, { data }) => {
          const saved = flagsToRole({
            is_admin: Boolean(data.is_admin),
            is_billing_manager: Boolean(data.is_billing_manager),
          });
          await showSavedRole(saved);
          toast({
            title: `${name} is now ${getRole(saved).withArticle}`,
            variant: "success",
          });
          void refreshPeople(queryClient, orgId);
        },
        onError: (error) => {
          toast({
            title: `Couldn't change ${firstName(member)}'s role`,
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive",
          });
        },
      },
    });

  function handleSave() {
    updateRole(
      { orgId, uid: member.user_id, data: roleToFlags(chosen) },
      // Only while this panel is still open: another person's may be by now.
      { onSuccess: onRoleSaved },
    );
  }

  // Puts the saved role in the list the page reads, so the row keeps it while
  // the list is read again.
  async function showSavedRole(saved: OrgRole) {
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
                  ? { ...row, ...roleToFlags(saved) }
                  : row,
              ),
            }
          : list,
    );
  }

  return {
    role,
    chosen,
    isSaving,
    setChosen: (choice: OrgRole) => setPicked(choice === role ? null : choice),
    handleSave,
  };
}
