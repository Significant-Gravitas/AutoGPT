"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import {
  getGetV2ListOrganizationMembersQueryKey,
  useDeleteV2RemoveMemberFromOrganization,
  usePatchV2UpdateMemberRole,
  type getV2ListOrganizationMembersResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { toast } from "@/components/molecules/Toast/use-toast";

import {
  roleLabel,
  roleToFlags,
  type OrgRole,
} from "../OrgRoleSelect/roleAccess";
import { refreshPeople } from "../../refreshPeople";
import { personName } from "./helpers";

interface PendingRole {
  userId: string;
  role: OrgRole;
}

export function useMemberActions(orgId: string) {
  const queryClient = useQueryClient();
  // The role being saved, which its row shows from the moment it is picked.
  const [pendingRole, setPendingRole] = useState<PendingRole | null>(null);
  const [memberToRemove, setMemberToRemove] =
    useState<OrgMemberResponse | null>(null);

  const { mutateAsync: updateRole, isPending: isUpdatingRole } =
    usePatchV2UpdateMemberRole({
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
    });

  const { mutateAsync: removeMember, isPending: isRemoving } =
    useDeleteV2RemoveMemberFromOrganization({
      mutation: {
        onError: (error) => {
          toast({
            title: "Failed to remove member",
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive",
          });
        },
      },
    });

  async function handleRoleChange(member: OrgMemberResponse, role: OrgRole) {
    setPendingRole({ userId: member.user_id, role });
    try {
      await updateRole({
        orgId,
        uid: member.user_id,
        data: roleToFlags(role),
      });
      await showSavedRole(member.user_id, role);
    } catch {
      return;
    } finally {
      setPendingRole(null);
    }
    toast({
      title: `${personName(member)} is now ${roleLabel(role)}`,
      variant: "success",
    });
    void refreshPeople(queryClient, orgId);
  }

  // Puts the saved role in the list the page reads, so the row keeps it while
  // the list is read again.
  async function showSavedRole(userId: string, role: OrgRole) {
    const queryKey = getGetV2ListOrganizationMembersQueryKey(orgId);
    await queryClient.cancelQueries({ queryKey });
    queryClient.setQueryData<getV2ListOrganizationMembersResponse>(
      queryKey,
      (list) =>
        list?.status === 200
          ? {
              ...list,
              data: list.data.map((row) =>
                row.user_id === userId ? { ...row, ...roleToFlags(role) } : row,
              ),
            }
          : list,
    );
  }

  async function handleRemoveConfirmed() {
    if (!memberToRemove) return;
    try {
      await removeMember({ orgId, uid: memberToRemove.user_id });
    } catch {
      // onError already surfaced the failure toast.
      return;
    }
    toast({
      title: `Removed ${personName(memberToRemove)}`,
      variant: "success",
    });
    setMemberToRemove(null);
    void refreshPeople(queryClient, orgId);
  }

  return {
    memberToRemove,
    setMemberToRemove,
    pendingRole,
    isUpdatingRole,
    isRemoving,
    handleRoleChange,
    handleRemoveConfirmed,
  };
}
