"use client";

import { useSearchParams } from "next/navigation";
import { useState } from "react";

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
  const allowedTabs = getAllowedTabs({ isAdmin });

  function handleTabChange(tab: string) {
    setRequested({ address, tab });
    const next = new URLSearchParams(searchParams);
    next.set("tab", tab);
    window.history.replaceState(null, "", `?${next}`);
  }

  return {
    activeTab: resolveTab(requested.tab, allowedTabs),
    canSeeInvitations: allowedTabs.includes("invitations"),
    handleTabChange,
  };
}
