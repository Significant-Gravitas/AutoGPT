"use client";

import { useOrgTeamStore } from "@/services/org-team/store";
import { dropPendingOpen } from "@/services/org-team/useOrganizationNavigation";
import { usePathname } from "next/navigation";
import { useEffect } from "react";

/**
 * Tells organization switches when the person reaches another page: one still
 * waiting to start is dropped, and one that was leaving a page has left it.
 */
export function usePageChange() {
  const pathname = usePathname();

  useEffect(() => {
    dropPendingOpen();
    useOrgTeamStore.getState().arriveAt(pathname);
  }, [pathname]);
}
