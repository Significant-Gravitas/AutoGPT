"use client";

import { useRouter } from "next/navigation";
import { getV2GetPersonalOrganizationContext } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useOrganizationNavigation } from "@/services/org-team/useOrganizationNavigation";
import { useBillingOrg } from "./useBillingOrg";

export const BILLING_PATH = "/settings/billing";
const HOME_PATH = "/home";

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
    const startPath = window.location.pathname;
    const target = isPersonalUnnamed ? await namePersonalOrg() : org;
    if (!target) return;
    const isElsewhere = target.id !== useOrgTeamStore.getState().activeOrgID;
    if (isElsewhere && !(await openOrganization(target.id))) return;
    // Opening it leads to Home. Anyone who chose another organization or went
    // to another page meanwhile stays there.
    const { pathname } = window.location;
    if (
      useOrgTeamStore.getState().activeOrgID !== target.id ||
      (pathname !== startPath && pathname !== HOME_PATH)
    )
      return;
    router.push(href);
    if (!isElsewhere) return;
    toast({
      title: `You're now in ${target.name}`,
      description: "Billing shows its plan.",
    });
  }

  return {
    openBilling,
    // Another organization has to open first, so a plain link won't do.
    needsSwitch: !isOpen,
    // Not one the person isn't in, or has left.
    canOpenBilling: isOpen || isPersonalUnnamed || org !== undefined,
  };
}

// The server names the person's own: the list can hold someone else's
// personal organization too.
async function namePersonalOrg() {
  try {
    const response = await getV2GetPersonalOrganizationContext();
    if (response.status !== 200) throw new Error("No personal organization");
    const { id, name } = response.data;
    useOrgTeamStore.getState().setPersonalOrgID(id);
    return { id, name };
  } catch {
    toast({
      title: "Couldn't open Billing",
      description: "Try again in a moment.",
      variant: "destructive",
    });
    return undefined;
  }
}
