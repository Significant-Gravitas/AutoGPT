"use client";

import { ReactNode } from "react";
import { usePathname, useSearchParams } from "next/navigation";
import { useGetSubscriptionStatus } from "@/app/api/__generated__/endpoints/credits/credits";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { environment } from "@/services/environment";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useOrgTeamStore } from "@/services/org-team/store";
import { decodeBuilderTenantScope } from "@/services/org-team/builder";
import { planScopeOf } from "./helpers";
import { useOnboarding } from "@/providers/onboarding/onboarding-provider";
import { PaywallModal } from "./PaywallModal";
import { WorkflowsMovedNotice } from "../components/WorkflowsMovedNotice/WorkflowsMovedNotice";

// Routes that bypass the paywall regardless of subscription state — primarily
// the credits page itself (the modal would render on top of itself), auth
// flows, account management, and admin areas the user needs even when locked
// out of Otto.
const PAYWALL_EXEMPT_PREFIXES = [
  "/profile",
  "/settings",
  "/admin",
  "/auth",
  "/login",
  "/signup",
  "/reset-password",
  "/error",
  "/unauthorized",
  "/health",
];

export function PaywallGate({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const { isLoggedIn } = useAuth();
  const { isPaymentEnabled } = usePlatformPayment();
  const { isOnboardingComplete } = useOnboarding();
  const { data: subscription, isLoading } = useGetSubscriptionStatus({
    query: {
      select: (res) => (res.status === 200 ? res.data : null),
      // Skip the call entirely when payment is off: nobody hits the paywall,
      // so there is no need to read /credits/subscription on every page load.
      enabled: isPaymentEnabled && isLoggedIn,
    },
  });

  // The picker sells a personal plan, which decides only in a personal
  // organization; until the organizations load, it waits rather than flash.
  const planScope = useOrgTeamStore(planScopeOf);
  const planScopePending = isLoggedIn && planScope === "unknown";

  // A chat runs on its own organization's plan: a team's, opened by its link
  // from a personal workspace, needs no personal one.
  const chatOrganizationId = searchParams.get("sessionId")
    ? decodeBuilderTenantScope(
        searchParams.get("organizationId"),
        searchParams.get("teamId"),
      )?.organizationId
    : null;
  const isTeamChat = useOrgTeamStore((state) =>
    state.orgs.some((org) => org.id === chatOrganizationId && !org.isPersonal),
  );

  const isExempt = PAYWALL_EXEMPT_PREFIXES.some((p) => pathname.startsWith(p));

  // Gate on the DB tier rather than has_active_stripe_subscription so a
  // transient Stripe outage (which would set the latter to False even for
  // active subscribers) doesn't lock out paying users. The DB tier is set
  // by Stripe webhooks and persists; only fresh users without any tier
  // change land on NO_TIER (the explicit "no active subscription" state).
  const shouldGate =
    isPaymentEnabled &&
    // Never gate a logged-out user — they're on their way to /login (e.g. via
    // the modal's own Log out button), and the modal must not linger or block
    // that exit.
    isLoggedIn &&
    // Onboarding has its own plan step. Unknown counts as unfinished, so the
    // paywall can't flash while that check is in flight.
    isOnboardingComplete === true &&
    !isLoading &&
    planScope === "personal" &&
    !isTeamChat &&
    !isExempt &&
    // Never gate local dev — running the stack locally shouldn't require a
    // Stripe subscription to reach Otto.
    !environment.isLocal() &&
    !!subscription &&
    subscription.tier === "NO_TIER";
  // The notice waits until the paywall is decided, so it can't open and then
  // be replaced by the paywall.
  const isGateDecided =
    !isPaymentEnabled ||
    (!isLoading && !planScopePending && isOnboardingComplete !== null);

  return (
    <>
      {children}
      {shouldGate && <PaywallModal />}
      {!shouldGate && isGateDecided && <WorkflowsMovedNotice />}
    </>
  );
}
