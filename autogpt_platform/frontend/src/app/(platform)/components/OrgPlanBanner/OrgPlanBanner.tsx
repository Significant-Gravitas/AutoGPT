"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Link } from "@/components/atoms/Link/Link";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { RENEW_PLAN_URL } from "@/services/org-team/plan-status";
import { useOrgPlanStatus } from "@/services/org-team/useOrgPlanStatus";
import { getBannerCopy } from "./helpers";

interface Props {
  className?: string;
  // The organization whose plan it tells of, such as a chat's own; the one
  // open in the app when left out.
  organizationId?: string | null;
}

export function OrgPlanBanner({ className, organizationId }: Props) {
  const { status } = useOrgPlanStatus(organizationId);
  const copy = status ? getBannerCopy(status) : null;
  if (!copy) return null;

  return (
    <div className={className} data-testid="org-plan-banner">
      <Alert variant={copy.variant} aria-live="polite">
        <div className="flex flex-wrap items-center gap-3">
          <AlertDescription className="min-w-[12rem] flex-1">
            {copy.message}
            {copy.action === "contact" ? (
              <>
                {" "}
                <Link href={RENEW_PLAN_URL} variant="secondary">
                  Contact us
                </Link>{" "}
                to renew.
              </>
            ) : null}
          </AlertDescription>
          {copy.action === "renew" ? (
            <Button
              as="NextLink"
              href={RENEW_PLAN_URL}
              variant="primary"
              size="small"
            >
              Renew
            </Button>
          ) : null}
        </div>
      </Alert>
    </div>
  );
}
