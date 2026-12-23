"use client";
import { useProActivation } from "@/services/pro-activation/useProActivation";
import { useOpenBilling } from "./useOpenBilling";
import { useUsageExperience } from "./useUsageExperience";

/** The open workspace's usage and what to do about it, or, in a chat, the
 *  chat's own organization's (`useUsageExperience`). */
export function useUsageActions(organizationId?: string | null) {
  const state = useUsageExperience(organizationId);
  const { openBilling } = useOpenBilling(organizationId);
  const activation = useProActivation();
  const acceptedProTrial = state.experience.freshProUsage;
  const target = state.experience.targetTier;
  const cycle: "monthly" | "yearly" = acceptedProTrial
    ? (state.trial?.offer?.billing_cycle ?? "monthly")
    : state.subscription?.billing_cycle === "yearly"
      ? "yearly"
      : "monthly";
  const prices =
    cycle === "yearly"
      ? state.subscription?.tier_costs_yearly
      : state.subscription?.tier_costs;
  const offer = {
    tier: target ?? ("PRO" as const),
    price:
      state.experience.isActiveTrial && state.trial?.cancel_at_period_end
        ? undefined
        : acceptedProTrial
          ? state.trial?.offer?.unit_amount
          : target
            ? prices?.[target]
            : undefined,
    currency: acceptedProTrial ? state.trial?.offer?.currency : "USD",
    cycle,
    freshUsage: acceptedProTrial,
    usageMultiplier:
      state.subscription?.tier_multipliers?.MAX &&
      state.subscription?.tier_multipliers?.PRO
        ? Math.round(
            (state.subscription.tier_multipliers.MAX /
              state.subscription.tier_multipliers.PRO) *
              10,
          ) / 10
        : undefined,
    disabled: activation.isBusy,
  };
  function upgrade() {
    if (acceptedProTrial) {
      void activation.start(
        window.location.pathname +
          window.location.search +
          window.location.hash,
      );
    } else {
      void openBilling(
        target === "MAX"
          ? "/settings/billing?upgrade=MAX"
          : "/settings/billing",
      );
    }
  }
  return { ...state, offer, upgrade };
}
