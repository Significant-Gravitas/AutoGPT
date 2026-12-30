import { useState } from "react";

import type { WaitingPlan } from "@/components/contextual/StartOrganization/helpers";
import { useWaitingPlan } from "@/components/contextual/StartOrganization/useWaitingPlan";
import { Key, storage } from "@/services/storage/local-storage";

export function usePlanBar() {
  const { plan, isLoading } = useWaitingPlan();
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
    isLoading,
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
