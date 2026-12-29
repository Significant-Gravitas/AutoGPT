"use client";

import { AutoRefillCard } from "./AutoRefillCard/AutoRefillCard";
import { BalanceCard } from "./BalanceCard/BalanceCard";
import { OrgCreditsManagedNotice } from "./OrgCreditsManagedNotice/OrgCreditsManagedNotice";
import { TransactionHistoryCard } from "./TransactionHistoryCard/TransactionHistoryCard";
import { UsageCard } from "./UsageCard/UsageCard";
import { useAutomationCreditsBalance } from "./useAutomationCreditsBalance";

export function AutomationCreditsTab() {
  const { isTeamOrg, isForbidden, balanceCents } =
    useAutomationCreditsBalance();

  if (!isTeamOrg) {
    return (
      <div className="flex flex-col gap-6">
        <BalanceCard index={0} />
        <AutoRefillCard index={1} />
        <UsageCard index={2} />
        <TransactionHistoryCard index={3} />
      </div>
    );
  }

  // A team organization's credits are added by AutoGPT, so there is no
  // auto-refill, and only its owner and billing managers see the balance.
  // Everyone sees the charges their role covers, which load once the wallet
  // has answered either way.
  return (
    <div className="flex flex-col gap-6">
      {isForbidden ? <OrgCreditsManagedNotice /> : <BalanceCard index={0} />}
      {balanceCents !== null || isForbidden ? (
        <>
          <UsageCard index={1} />
          <TransactionHistoryCard index={2} />
        </>
      ) : null}
    </div>
  );
}
