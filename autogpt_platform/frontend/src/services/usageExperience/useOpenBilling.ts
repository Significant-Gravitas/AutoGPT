"use client";

import { useRouter } from "next/navigation";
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
  const { org, isOpen } = useBillingOrg(organizationId);

  async function openBilling(href = BILLING_PATH) {
    if (isOpen) {
      router.push(href);
      return;
    }
    if (!org) return;
    const startPath = window.location.pathname;
    await openOrganization(org.id);
    // Opening it leads to Home. Anyone who chose another organization or went
    // to another page meanwhile stays there.
    const { pathname } = window.location;
    if (
      useOrgTeamStore.getState().activeOrgID !== org.id ||
      (pathname !== startPath && pathname !== HOME_PATH)
    )
      return;
    router.push(href);
    toast({
      title: `You're now in ${org.name}`,
      description: "The chat you came from uses its plan.",
    });
  }

  return {
    openBilling,
    // Another organization has to open first, so a plain link won't do.
    needsSwitch: !isOpen,
    // Not one the person isn't in, or has left.
    canOpenBilling: isOpen || org !== undefined,
  };
}
