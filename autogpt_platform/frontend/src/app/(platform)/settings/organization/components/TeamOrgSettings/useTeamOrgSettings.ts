"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";

import { useBillingStatus } from "@/hooks/useIsBillingEnabled";

import { getAllowedTabs, resolveTab } from "./helpers";

interface Args {
  isAdmin: boolean;
}

export function useTeamOrgSettings({ isAdmin }: Args) {
  const searchParams = useSearchParams();
  const [requestedTab, setRequestedTab] = useState<string | null>(() =>
    searchParams.get("tab"),
  );
  const { isBillingEnabled, isResolved } = useBillingStatus();
  const allowedTabs = getAllowedTabs({
    isAdmin,
    hasSpendTab: isResolved && !isBillingEnabled,
  });

  const router = useRouter();
  const spendMoved = isBillingEnabled && searchParams.get("tab") === "billing";
  useEffect(
    function openBillingInstead() {
      if (spendMoved) router.replace("/settings/billing");
    },
    [spendMoved, router],
  );

  return {
    activeTab: resolveTab(requestedTab, allowedTabs),
    canSeeInvitations: allowedTabs.includes("invitations"),
    hasSpendTab: allowedTabs.includes("billing"),
    handleTabChange: setRequestedTab,
  };
}
