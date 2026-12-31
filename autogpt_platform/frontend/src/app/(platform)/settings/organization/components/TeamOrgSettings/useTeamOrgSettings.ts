"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";

import { useBillingStatus } from "@/hooks/useIsBillingEnabled";

import { getAllowedTabs, resolveTab } from "./helpers";

interface Args {
  isAdmin: boolean;
}

// The open tab is the one the address names, so a link to another tab works
// while the page is open. A clicked tab opens at once and goes into the
// address, or a link to the tab the address still named would do nothing.
export function useTeamOrgSettings({ isAdmin }: Args) {
  const searchParams = useSearchParams();
  const address = searchParams.get("tab");
  const [requested, setRequested] = useState({ address, tab: address });
  if (requested.address !== address) setRequested({ address, tab: address });
  const { isBillingEnabled, isResolved } = useBillingStatus();
  const allowedTabs = getAllowedTabs({
    isAdmin,
    hasSpendTab: isResolved && !isBillingEnabled,
  });

  const router = useRouter();
  const spendMoved = isBillingEnabled && address === "billing";
  useEffect(
    function openBillingInstead() {
      if (spendMoved) router.replace("/settings/billing");
    },
    [spendMoved, router],
  );

  function handleTabChange(tab: string) {
    setRequested({ address, tab });
    const next = new URLSearchParams(searchParams);
    next.set("tab", tab);
    window.history.replaceState(null, "", `?${next}`);
  }

  return {
    activeTab: resolveTab(requested.tab, allowedTabs),
    canSeeInvitations: allowedTabs.includes("invitations"),
    hasSpendTab: allowedTabs.includes("billing"),
    handleTabChange,
  };
}
