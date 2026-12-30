import { useRouter } from "next/navigation";
import { useEffect } from "react";

import { getInvitationHref } from "@/components/contextual/InvitationSheet/helpers";
import { usePlaceNow } from "@/components/layout/Navbar/components/OrganizationSwitcher/usePlaceNow";
import { useOrgTeamStore } from "@/services/org-team/store";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";

/** The person's own place has no such settings: an old link opens Home, where
 *  an invitation that waits is answered. */
export function useLeaveInOwnPlace() {
  const router = useRouter();
  const place = usePlaceNow();

  useEffect(() => {
    if (place !== "own") return;
    // Whoever left an organization, from here say, asked for no invitation. The
    // store remembers it: leaving one mounts this page anew.
    const hasSwitched = useOrgTeamStore.getState().switchCount > 0;
    router.replace(hasSwitched ? HOME_PATH : getInvitationHref());
  }, [place, router]);

  return { place };
}
