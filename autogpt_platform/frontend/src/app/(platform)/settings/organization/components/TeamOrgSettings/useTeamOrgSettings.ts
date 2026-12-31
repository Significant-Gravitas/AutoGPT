"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";

import { useBillingStatus } from "@/hooks/useIsBillingEnabled";

import { getAllowedTabs, resolveTab, SPEND_TAB } from "./helpers";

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
  const allowedTabs = getAllowedTabs(isAdmin);

  // Spend was a tab here. It is part of Billing now, or a page of its own on an
  // installation without Billing, where its tab leads.
  const router = useRouter();
  const isSpendAsked = isResolved && address === SPEND_TAB;
  const spendPage = isBillingEnabled ? "/settings/billing" : "/settings/spend";
  useEffect(
    function openSpendWhereItIs() {
      if (isSpendAsked) router.replace(spendPage);
    },
    [isSpendAsked, spendPage, router],
  );

  function handleTabChange(tab: string) {
    if (tab === SPEND_TAB) {
      router.push(spendPage);
      return;
    }
    setRequested({ address, tab });
    const next = new URLSearchParams(searchParams);
    next.set("tab", tab);
    window.history.replaceState(null, "", `?${next}`);
  }

  return {
    activeTab: resolveTab(requested.tab, allowedTabs),
    canSeeInvitations: allowedTabs.includes("invitations"),
    hasSpendTab: isResolved && !isBillingEnabled,
    handleTabChange,
  };
}
