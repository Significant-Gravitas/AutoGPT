import { useState } from "react";

import { planKey } from "@/components/contextual/StartOrganization/helpers";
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
    const key = planKey(plan);
    if (!key) return;
    storage.set(Key.TEAM_PLAN_BAR_DISMISSED, key);
    setHidden(key);
  }

  return {
    plan,
    isLoading: waiting.isLoading || (waiting.plan !== null && !isResolved),
    isVisible: plan !== null && hidden !== planKey(plan),
    handleHide,
  };
}
