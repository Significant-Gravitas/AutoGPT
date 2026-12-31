"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import {
  getV2ListOrganizationMembers,
  usePostV2TransferOrganizationOwnership,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";

import { refreshPeople } from "../../../../refreshPeople";
import { useShowSavedMembers } from "../../useShowSavedMembers";

interface Args {
  org: OrgResponse;
  member: OrgMemberResponse;
  onHandedOver: () => void;
}

export function useHandoverDialog({ org, member, onHandedOver }: Args) {
  const queryClient = useQueryClient();
  const showSavedMembers = useShowSavedMembers(org.id);
  const [state, setState] = useState<
    "asking" | "busy" | "unchanged" | "unknown" | "done"
  >("asking");
  const { mutateAsync: transfer } = usePostV2TransferOrganizationOwnership();

  async function handOver() {
    setState("busy");
    try {
      await transfer({ orgId: org.id, data: { new_owner_id: member.user_id } });
    } catch {
      await check();
      return;
    }
    await finish();
  }

  // A failure can be an answer that got lost, so who owns it now is read
  // before anything is said about it.
  async function check() {
    setState("busy");
    const ownerId = await readOwnerId(org.id);
    if (ownerId === member.user_id) {
      await finish();
      return;
    }
    setState(ownerId ? "unchanged" : "unknown");
  }

  // The page changes with it, the reader's own rights first of all, so it is
  // ready before the dialog goes. The last owner stays an admin.
  async function finish() {
    await showSavedMembers((row) => {
      const isOwner = row.user_id === member.user_id;
      return {
        ...row,
        is_owner: isOwner,
        is_admin: row.is_admin || row.is_owner || isOwner,
      };
    });
    await refreshPeople(queryClient, org.id);
    setState("done");
    onHandedOver();
  }

  return { state, handOver, check };
}

async function readOwnerId(orgId: string) {
  try {
    const response = await getV2ListOrganizationMembers(orgId);
    if (response.status !== 200) return undefined;
    return response.data.find((member) => member.is_owner)?.user_id;
  } catch {
    return undefined;
  }
}
