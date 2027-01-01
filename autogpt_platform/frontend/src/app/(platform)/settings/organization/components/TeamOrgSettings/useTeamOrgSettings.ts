"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";

import { useBillingStatus } from "@/hooks/useIsBillingEnabled";

import { useAddressParam } from "../../useAddressParam";
import { resolveTab, SPEND_TAB } from "./helpers";

export function useTeamOrgSettings() {
  const [tab, setTab] = useAddressParam("tab");
  const { isBillingEnabled, isResolved } = useBillingStatus();
  // An installation without Billing keeps Spend here, for every member: the
  // server shows each their own share.
  const hasSpendTab = isResolved && !isBillingEnabled;

  const router = useRouter();
  const spendMoved = isBillingEnabled && tab === SPEND_TAB;
  useEffect(
    function openBillingInstead() {
      if (spendMoved) router.replace("/settings/billing");
    },
    [spendMoved, router],
  );

  return { activeTab: resolveTab(tab, hasSpendTab), hasSpendTab, setTab };
}
