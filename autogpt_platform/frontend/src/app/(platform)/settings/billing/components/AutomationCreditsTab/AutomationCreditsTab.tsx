"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { usePlanScope } from "@/services/org-team/usePlanScope";

import { AutoRefillCard } from "./AutoRefillCard/AutoRefillCard";
import { BalanceCard } from "./BalanceCard/BalanceCard";
import { TransactionHistoryCard } from "./TransactionHistoryCard/TransactionHistoryCard";
import { UsageCard } from "./UsageCard/UsageCard";

export function AutomationCreditsTab() {
  // Whose credits these are isn't known yet.
  if (usePlanScope() !== "personal")
    return <Skeleton className="h-40 rounded-2xl" />;

  return (
    <div className="flex flex-col gap-6">
      <BalanceCard index={0} />
      <AutoRefillCard index={1} />
      <UsageCard index={2} />
      <TransactionHistoryCard index={3} />
    </div>
  );
}
