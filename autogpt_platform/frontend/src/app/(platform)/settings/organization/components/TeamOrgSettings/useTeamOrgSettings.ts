"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";

import { useBillingStatus } from "@/hooks/useIsBillingEnabled";

import { useAddressParam } from "../../useAddressParam";
import { resolveTab, SPEND_TAB } from "./helpers";

export function useTeamOrgSettings() {
  const [tab, setTab] = useAddressParam("tab");
  const { isBillingEnabled, isResolved } = useBillingStatus();

  // Spend is part of Billing, or a page of its own on an installation without
  // Billing.
  const router = useRouter();
  const isSpendAsked = isResolved && tab === SPEND_TAB;
  const spendPage = isBillingEnabled ? "/settings/billing" : "/settings/spend";
  useEffect(
    function openSpendWhereItIs() {
      if (isSpendAsked) router.replace(spendPage);
    },
    [isSpendAsked, spendPage, router],
  );

  return { activeTab: resolveTab(tab), setTab };
}
