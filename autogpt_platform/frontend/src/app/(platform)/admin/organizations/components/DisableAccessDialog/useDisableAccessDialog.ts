"use client";

import { useGetAdminGetOrganizationAccess } from "@/app/api/__generated__/endpoints/admin/admin";
import { okData } from "@/app/api/helpers";
import { useState } from "react";
import { describeWaitingSetup } from "../../helpers";

interface Args {
  userId: string;
  onConfirm: () => Promise<boolean>;
}

export function useDisableAccessDialog({ userId, onConfirm }: Args) {
  const [isOpen, setIsOpen] = useState(false);
  const statusQuery = useGetAdminGetOrganizationAccess(userId, {
    query: { select: okData, enabled: isOpen },
  });

  async function confirm() {
    if (await onConfirm()) setIsOpen(false);
  }

  return {
    isOpen,
    setIsOpen,
    owned: statusQuery.data?.owned_organizations,
    isLoadingOwned: statusQuery.isLoading,
    waitingSetup: describeWaitingSetup(statusQuery.data),
    confirm,
  };
}
