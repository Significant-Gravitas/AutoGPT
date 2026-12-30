import { useRouter } from "next/navigation";
import { useEffect, useRef } from "react";

import { getInvitationHref } from "@/components/contextual/InvitationSheet/helpers";
import { usePlaceNow } from "@/components/layout/Navbar/components/OrganizationSwitcher/usePlaceNow";
import { HOME_PATH } from "@/services/org-team/useOrganizationNavigation";

/** The person's own place has no such settings: an old link opens Home, where
 *  an invitation that waits is answered. */
export function useLeaveInOwnPlace() {
  const router = useRouter();
  const place = usePlaceNow();
  const wasInOrganization = useRef(false);

  useEffect(() => {
    if (place === "organization") wasInOrganization.current = true;
    if (place !== "own") return;
    // Whoever leaves the organization from here asked for no invitation.
    router.replace(wasInOrganization.current ? HOME_PATH : getInvitationHref());
  }, [place, router]);

  return { isInOrganization: place === "organization" || place === "failed" };
}
