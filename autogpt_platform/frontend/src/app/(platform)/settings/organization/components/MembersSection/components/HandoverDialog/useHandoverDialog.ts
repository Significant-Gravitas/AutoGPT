"use client";

import { useQueryClient } from "@tanstack/react-query";

import { usePostV2TransferOrganizationOwnership } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";

import { refreshPeople } from "../../../../refreshPeople";

interface Args {
  org: OrgResponse;
  member: OrgMemberResponse;
  onHandedOver: () => void;
}

export function useHandoverDialog({ org, member, onHandedOver }: Args) {
  const queryClient = useQueryClient();
  const { mutate, isPending, isError, isSuccess } =
    usePostV2TransferOrganizationOwnership({
      mutation: {
        // The page changes with it, the reader's own rights first of all, so
        // it is ready before the dialog goes.
        onSuccess: async () => {
          await refreshPeople(queryClient, org.id);
          onHandedOver();
        },
        // It may have gone through though its answer was lost.
        onError: () => void refreshPeople(queryClient, org.id),
      },
    });

  return {
    isHandingOver: isPending,
    hasFailed: isError,
    isDone: isSuccess,
    handOver: () =>
      mutate({ orgId: org.id, data: { new_owner_id: member.user_id } }),
  };
}
