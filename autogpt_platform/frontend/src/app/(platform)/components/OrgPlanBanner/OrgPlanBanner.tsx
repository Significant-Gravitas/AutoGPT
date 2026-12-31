"use client";

import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { PlanRenewalAction } from "./components/PlanRenewalAction/PlanRenewalAction";
import { getBannerCopy } from "./helpers";

interface Props {
  className?: string;
  // The organization whose plan it tells of, such as a chat's own; the one
  // open in the app when left out.
  organizationId?: string | null;
  // Home says itself that this organization's plan ends or has ended, and
  // leaves only the grace days between the two to the banner.
  isToldOnHome?: boolean;
}

export function OrgPlanBanner({
  className,
  organizationId,
  isToldOnHome = false,
}: Props) {
  const { status } = useOrgPlanStatus(organizationId);
  const copy = status ? getBannerCopy(status) : null;
  if (!copy || (isToldOnHome && status?.state !== "grace")) return null;

  return (
    <div className={className} data-testid="org-plan-banner">
      <Alert variant={copy.variant} aria-live="polite">
        <div className="flex flex-wrap items-center gap-3">
          <AlertDescription className="min-w-[12rem] flex-1">
            {copy.message}
            {copy.action === "contact" ? (
              <PlanRenewalAction action="contact" />
            ) : null}
          </AlertDescription>
          {copy.action === "renew" ? (
            <PlanRenewalAction action="renew" renewAs="button" />
          ) : null}
        </div>
      </Alert>
    </div>
  );
}
