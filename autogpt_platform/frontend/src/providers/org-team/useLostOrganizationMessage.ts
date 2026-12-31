"use client";

import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { insistOnHomeAfterLoss } from "@/services/org-team/insist-on-home";
import {
  isTeamOrgActive,
  type LostOrg,
  useOrgTeamStore,
} from "@/services/org-team/store";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";
import { useRouter } from "next/navigation";
import { useEffect, useRef } from "react";

/**
 * Says which organization somebody is no longer in, and why. Whoever had it
 * open goes to their own Home: the page they were on was the organization's.
 */
export function useLostOrganizationMessage() {
  const router = useRouter();
  const lostOrg = useOrgTeamStore((state) => state.lostOrg);
  const signedInID = useAuthStore((state) => state.user?.id ?? null);

  const stopInsisting = useRef(() => {});
  const takeDown = useRef(() => {});

  // It names an organization: whoever uses the browser next isn't told.
  useEffect(
    () => () => {
      stopInsisting.current();
      takeDown.current();
    },
    [signedInID],
  );

  useEffect(() => {
    if (!lostOrg) return;
    useOrgTeamStore.getState().forgetLostOrg();
    stopInsisting.current();
    if (lostOrg.wasOpen) {
      router.replace(HOME_PATH);
      const userID = useAuthStore.getState().user?.id;
      stopInsisting.current = insistOnHomeAfterLoss({
        isWanted: () => useAuthStore.getState().user?.id === userID,
        homePath: HOME_PATH,
        goHome: () => router.replace(HOME_PATH),
      });
    }
    const message = toast({
      title: `You're no longer in ${lostOrg.name ?? "your organization"}`,
      description: describeLoss(lostOrg),
      replaceKey: "place",
      // It is said once, and nothing else on the page says why the work of
      // the others is gone, so it waits to be closed.
      duration: Infinity,
    });
    takeDown.current = message.dismiss;
  }, [lostOrg, router]);
}

function describeLoss({ isDeleted }: LostOrg) {
  const reason = isDeleted
    ? "This organization has been deleted."
    : "You were removed.";
  // Another company's organization can be the one that opened instead.
  return isTeamOrgActive(useOrgTeamStore.getState())
    ? reason
    : `${reason} You're back in your personal account.`;
}
