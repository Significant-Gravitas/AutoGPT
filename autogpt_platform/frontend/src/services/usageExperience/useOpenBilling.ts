"use client";

import { useRouter } from "next/navigation";
import { getV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { startPendingOpen } from "@/services/org-team/pending-open";
import { type Org, useOrgTeamStore } from "@/services/org-team/store";
import {
  HOME_PATH,
  useOrganizationNavigation,
} from "@/services/org-team/useOrganizationNavigation";
import { useBillingOrg } from "./useBillingOrg";

export const BILLING_PATH = "/settings/billing";

/**
 * Opens Billing for `organizationId` (`useBillingOrg`). Billing shows the open
 * organization's plan, so another one is opened first.
 */
export function useOpenBilling(organizationId?: string | null) {
  const router = useRouter();
  const { openOrganization } = useOrganizationNavigation();
  const { org, isOpen, isPersonalUnnamed } = useBillingOrg(organizationId);

  async function openBilling(href = BILLING_PATH) {
    if (isOpen) {
      router.push(href);
      return;
    }
    const isUserHere = watchUser();
    const start = getPlace();
    if (isPersonalUnnamed) {
      const isWanted = startPendingOpen();
      const personal = await namePersonalOrg();
      // They moved on while the server was asked: nothing switches.
      if (!isWanted() || !isUserHere() || getPlace() !== start) return;
      if (!personal) {
        toast({
          title: "Couldn't open Billing",
          description: "Try again in a moment.",
          variant: "destructive",
        });
        return;
      }
      useOrgTeamStore.getState().setPersonalOrgID(personal.id);
      await openBillingIn(personal);
      return;
    }
    if (org) await openBillingIn(org);

    async function openBillingIn(target: Pick<Org, "id" | "name">) {
      const isElsewhere = target.id !== useOrgTeamStore.getState().activeOrgID;
      if (isElsewhere && !(await openOrganization(target.id))) return;
      // Opening it leads to Home, with no chat open. Anyone who chose another
      // organization, page or chat meanwhile stays there.
      if (
        !isUserHere() ||
        useOrgTeamStore.getState().activeOrgID !== target.id ||
        ![start, HOME_PATH].includes(getPlace())
      )
        return;
      router.push(href);
      if (!isElsewhere) return;
      toast({
        title: `You're now in ${target.name}`,
        description: "Billing shows its plan.",
      });
    }
  }

  return {
    openBilling,
    // Another organization has to open first, so a plain link won't do.
    needsSwitch: !isOpen,
    // Not one the person isn't in, or has left.
    canOpenBilling: isOpen || isPersonalUnnamed || org !== undefined,
  };
}

// The page, and the chat open on it.
function getPlace() {
  const { pathname, search } = window.location;
  const sessionId = new URLSearchParams(search).get("sessionId");
  return sessionId ? `${pathname}?sessionId=${sessionId}` : pathname;
}

function watchUser() {
  const userID = useAuthStore.getState().user?.id;
  return () => useAuthStore.getState().user?.id === userID;
}

// The server names the person's own: the list can hold someone else's
// personal organization too.
async function namePersonalOrg() {
  try {
    const response = await getV2GetPersonalOrganizationContext();
    return response.status === 200 ? response.data : null;
  } catch {
    return null;
  }
}
