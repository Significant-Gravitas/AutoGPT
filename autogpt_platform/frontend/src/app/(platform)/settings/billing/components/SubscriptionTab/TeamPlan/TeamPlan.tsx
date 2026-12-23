"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { AutopilotUsageCard } from "../AutopilotUsageCard/AutopilotUsageCard";
import { TeamPlanCard } from "./components/TeamPlanCard";
import { hasUsage } from "./helpers";
import { useTeamPlan } from "./useTeamPlan";

// Billing's Subscription tab in a team organization: the organization's plan
// and the viewer's usage of it, with no personal plan to look at or buy.
export function TeamPlan() {
  const { plan, orgName, isLoading, isError, retry } = useTeamPlan();

  if (isLoading) return <Skeleton className="h-40 rounded-2xl" />;
  if (isError || !plan)
    return (
      <ErrorCard
        context="your organization's plan"
        onRetry={() => void retry()}
      />
    );

  return (
    <div className="flex flex-col gap-4">
      <TeamPlanCard plan={plan} orgName={orgName} />
      {hasUsage(plan) ? <AutopilotUsageCard index={1} /> : null}
      {plan.state === "not_required" ? null : (
        <Text variant="small" tone="muted" className="mx-1">
          If you have a plan of your own, it and its invoices are in your
          personal organization. Switch to it from the account menu.
        </Text>
      )}
    </div>
  );
}
