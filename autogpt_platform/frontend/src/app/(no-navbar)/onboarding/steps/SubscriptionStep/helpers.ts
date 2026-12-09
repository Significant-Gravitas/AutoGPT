import {
  PLAN_KEYS,
  PLANS,
  type PlanDef,
} from "@/components/molecules/PlanCard/plans";

// The plan step highlights no plan, so Max drops the "Best value" styling it
// has in PLANS.
export const ONBOARDING_PLANS: PlanDef[] = PLANS.map((plan) =>
  plan.key === PLAN_KEYS.PRO || plan.key === PLAN_KEYS.MAX
    ? { ...plan, highlighted: false, badge: null }
    : plan,
);
