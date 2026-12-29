"use client";

import { toast } from "@/components/molecules/Toast/use-toast";
import { useOrgTeamStore } from "@/services/org-team/store";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";
import { useRouter } from "next/navigation";
import { useEffect } from "react";

/**
 * Takes somebody who lost the organization they had open to their own Home,
 * and says why: the page they were on was the organization's.
 */
export function useLostOrganizationMessage() {
  const router = useRouter();
  const lostOrg = useOrgTeamStore((state) => state.lostOrg);

  useEffect(() => {
    if (!lostOrg) return;
    useOrgTeamStore.getState().forgetLostOrg();
    router.replace(HOME_PATH);
    toast({
      title: `You're no longer in ${lostOrg.name}`,
      description: `${lostOrg.isDeleted ? "This organization has been deleted." : "You were removed."} You're back in your personal account.`,
      replaceKey: "place",
    });
  }, [lostOrg, router]);
}
