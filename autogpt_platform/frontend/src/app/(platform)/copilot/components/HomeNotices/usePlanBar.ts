import { useState } from "react";

import type { WaitingPlan } from "@/components/contextual/StartOrganization/helpers";
import { useWaitingPlan } from "@/components/contextual/StartOrganization/useWaitingPlan";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { Key, storage } from "@/services/storage/local-storage";

export function usePlanBar() {
  // Without payments the dialog says nothing of plans, so neither does Home.
  const { isPaymentEnabled, isResolved, isError } = usePlatformPayment();
  const waiting = useWaitingPlan();
  const plan = isPaymentEnabled || isError ? waiting.plan : null;
  const [hidden, setHidden] = useState(() =>
    storage.get(Key.TEAM_PLAN_BAR_DISMISSED),
  );

  function handleHide() {
    if (!plan) return;
    storage.set(Key.TEAM_PLAN_BAR_DISMISSED, markOf(plan));
    setHidden(markOf(plan));
  }

  return {
    plan,
    isLoading: waiting.isLoading || (waiting.plan !== null && !isResolved),
    isVisible: plan !== null && hidden !== markOf(plan),
    handleHide,
  };
}

// A plan has no id here; one with other terms or another name counts as new.
function markOf({ name, terms }: WaitingPlan) {
  return JSON.stringify([
    name,
    terms?.tier,
    terms?.seats,
    terms?.ends_at,
    terms?.credits,
  ]);
}
