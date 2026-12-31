"use client";

import { notFound, useRouter } from "next/navigation";
import { useEffect } from "react";

import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useBillingStatus } from "@/hooks/useIsBillingEnabled";
import { useOrgTeamStore } from "@/services/org-team/store";
import { usePlanScope } from "@/services/org-team/usePlanScope";

import { OrgSpend } from "./components/OrgSpend/OrgSpend";

// Where a team organization's credits went, on an installation without Billing.
// With payments on, Billing has it.
export default function SettingsSpendPage() {
  const router = useRouter();
  const { isBillingEnabled, isResolved } = useBillingStatus();
  const isOnBilling = isResolved && isBillingEnabled;
  const planScope = usePlanScope();
  const retryLookup = useOrgTeamStore((state) => state.retryLookup);

  useEffect(() => {
    if (isOnBilling) router.replace("/settings/billing");
  }, [isOnBilling, router]);

  if (!isResolved || isOnBilling || planScope === "pending") return null;
  if (planScope === "personal") notFound();
  if (planScope === "unknown")
    return (
      <ErrorCard
        responseError={{ message: "We couldn't load your organizations." }}
        context="your organizations"
        onRetry={retryLookup}
      />
    );
  return <OrgSpend />;
}
