"use client";

import { ReactNode, useEffect, useState } from "react";

import useCredits from "@/hooks/useCredits";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { usePlatformPayment } from "@/hooks/usePlatformPayment";
import { useActiveOrgWallet } from "@/services/org-team/useActiveOrgWallet";
import { useOpeningWallet } from "@/services/org-team/useOpeningWallet";
import { useOnboarding } from "@/providers/onboarding/onboarding-provider";

import { DailyTopUpAutoOpener } from "./DailyTopUpAutoOpener";
import { TopUpDialog } from "./TopUpDialog/TopUpDialog";
import { TopUpPromptContext } from "./useTopUpPrompt";

interface Props {
  children: ReactNode;
}

export function TopUpPromptProvider({ children }: Props) {
  const { user, isLoggedIn } = useAuth();
  const identityKey = user?.id ?? null;
  const { isPaymentEnabled: isBillingEnabled } = usePlatformPayment();
  // A team organization's credits can't be bought, so nothing here nudges
  // anyone to top one up.
  const { isTeamOrg } = useActiveOrgWallet();
  const { mayAsk, mayShow } = useOpeningWallet();
  const canPromptTopUp = isLoggedIn && !isTeamOrg && mayAsk;
  const { isOnboardingComplete } = useOnboarding();
  const { credits, autoTopUpConfig } = useCredits({
    identityKey,
    fetchInitialCredits: canPromptTopUp,
    fetchInitialAutoTopUpConfig: canPromptTopUp,
  });

  // Backend treats amount === 0 as disabled, so auto-refill only actually
  // refills when amount > 0; suppress the nudge only then.
  const autoRefillEnabled = !!autoTopUpConfig && autoTopUpConfig.amount > 0;
  // Requiring `autoTopUpConfig !== null` serves two purposes. Both fetches
  // resolve independently, so it avoids a user with auto-refill enabled briefly
  // looking out-of-credits (config still null) and firing the daily modal
  // spuriously. It is also fail-closed by design: if GET /credits/auto-top-up
  // errors, autoTopUpConfig stays null and the prompt stays hidden, rather than
  // risk nudging a user who actually has auto-refill enabled.
  // A new account has 0 credits until onboarding sets up its plan.
  const isOutOfCredits =
    !!isBillingEnabled &&
    !isTeamOrg &&
    mayShow &&
    isOnboardingComplete === true &&
    credits !== null &&
    credits <= 0 &&
    autoTopUpConfig !== null &&
    !autoRefillEnabled;

  const [isOpen, setIsOpen] = useState(false);

  useEffect(() => {
    setIsOpen(false);
  }, [identityKey]);

  function openTopUp() {
    setIsOpen(true);
  }

  function closeTopUp() {
    setIsOpen(false);
  }

  return (
    <TopUpPromptContext.Provider
      value={{ isOutOfCredits, openTopUp, closeTopUp }}
    >
      {children}
      <TopUpDialog
        key={identityKey ?? "anonymous"}
        isOpen={isOpen && !isTeamOrg}
        onClose={closeTopUp}
      />
      {isOutOfCredits && <DailyTopUpAutoOpener />}
    </TopUpPromptContext.Provider>
  );
}
