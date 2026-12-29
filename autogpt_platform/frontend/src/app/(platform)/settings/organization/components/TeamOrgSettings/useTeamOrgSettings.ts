"use client";

import { useSearchParams } from "next/navigation";
import { useState } from "react";

import { resolveTab } from "./helpers";

// The open tab is the one the address names, so a link to another tab works
// while the page is open. A clicked tab opens at once and goes into the
// address, or a link to the tab the address still named would do nothing.
export function useTeamOrgSettings() {
  const searchParams = useSearchParams();
  const address = searchParams.get("tab");
  const [requested, setRequested] = useState({ address, tab: address });
  if (requested.address !== address) setRequested({ address, tab: address });

  function handleTabChange(tab: string) {
    setRequested({ address, tab });
    const next = new URLSearchParams(searchParams);
    next.set("tab", tab);
    window.history.replaceState(null, "", `?${next}`);
  }

  return {
    activeTab: resolveTab(requested.tab),
    handleTabChange,
  };
}
