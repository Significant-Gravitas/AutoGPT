"use client";

import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { insistOnHomeAfterLoss } from "@/services/org-team/insist-on-home";
import { useOrgTeamStore } from "@/services/org-team/store";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";
import { useRouter } from "next/navigation";
import { useEffect, useRef } from "react";

/**
 * Takes somebody who lost the organization they had open to their own Home,
 * and says why: the page they were on was the organization's.
 */
export function useLostOrganizationMessage() {
  const router = useRouter();
  const lostOrg = useOrgTeamStore((state) => state.lostOrg);

  const stopInsisting = useRef(() => {});

  useEffect(() => () => stopInsisting.current(), []);

  useEffect(() => {
    if (!lostOrg) return;
    useOrgTeamStore.getState().forgetLostOrg();
    stopInsisting.current();
    router.replace(HOME_PATH);
    const userID = useAuthStore.getState().user?.id;
    stopInsisting.current = insistOnHomeAfterLoss({
      isWanted: () => useAuthStore.getState().user?.id === userID,
      homePath: HOME_PATH,
      goHome: () => router.replace(HOME_PATH),
    });
    toast({
      title: `You're no longer in ${lostOrg.name}`,
      description: `${lostOrg.isDeleted ? "This organization has been deleted." : "You were removed."} You're back in your personal account.`,
      replaceKey: "place",
    });
  }, [lostOrg, router]);
}
