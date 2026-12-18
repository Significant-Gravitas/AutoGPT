"use client";

import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetCopilotUsageQueryKey,
  usePostV2BuyUsageReset,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { getGetV1GetUserCreditsQueryKey } from "@/app/api/__generated__/endpoints/credits/credits";
import type { UsageResetResponse } from "@/app/api/__generated__/models/usageResetResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { formatExactReset } from "@/services/usageExperience/resetTime";
import {
  describePurchaseFailure,
  grantedMessage,
  isOfferStale,
  newPurchaseKey,
  PAID_RESET_SUPPORT_URL,
  purchaseRefusal,
  rememberReturnPath,
} from "./helpers";

interface Args {
  /** The price the customer is shown, which is the price they agree to. */
  priceCredits: number;
  /** How the customer is told it will be paid. */
  payWith: "credits" | "card";
  onBought?: () => void;
  /** Leaves for Stripe's checkout; replaced in tests. */
  goToCheckout?: (url: string) => void;
}

type Outcome = "bought" | "checkout" | "refund_due" | "refused" | "failed";

function leaveForCheckout(url: string) {
  window.location.assign(url);
}

/** One attempt at the purchase, told to the customer as it ends. */
async function attemptPurchase(
  buy: () => Promise<{ status: number; data: unknown }>,
  goToCheckout: (url: string) => void,
) {
  try {
    const response = await buy();
    if (response.status !== 200) throw new Error();
    const answer = response.data as UsageResetResponse;
    if (answer.status === "payment_required") {
      if (!answer.checkout_url) throw new Error();
      // Nothing is reset until the card payment goes through.
      rememberReturnPath(window.location.pathname + window.location.search);
      goToCheckout(answer.checkout_url);
      return "checkout" satisfies Outcome;
    }
    toast({
      title: "Your limits are reset",
      description: grantedMessage(formatExactReset(answer.resets_at)),
    });
    return "bought" satisfies Outcome;
  } catch (error) {
    const refusal = purchaseRefusal(error);
    const needsSupport =
      refusal?.code === "refund_due" ||
      refusal?.code === "card_resets_blocked" ||
      refusal?.code === "payment_reversed";
    toast({
      title: "Couldn’t reset your limits",
      description: describePurchaseFailure(error),
      variant: "destructive",
      action: needsSupport ? (
        <a href={PAID_RESET_SUPPORT_URL}>Contact support</a>
      ) : undefined,
    });
    if (refusal?.code === "refund_due" || refusal?.code === "payment_reversed")
      return "refund_due" satisfies Outcome;
    return (
      // Refused: the dialog's offer is stale. Anything else (the network,
      // a server error) may be retried as it stands, with the same key.
      (isOfferStale(error) ? "refused" : "failed") satisfies Outcome
    );
  }
}

export function usePaidResetPurchase({
  priceCredits,
  payWith,
  onBought,
  goToCheckout = leaveForCheckout,
}: Args) {
  const queryClient = useQueryClient();
  const buy = usePostV2BuyUsageReset();
  const [isOpen, setIsOpen] = useState(false);
  const [isLeaving, setIsLeaving] = useState(false);
  // Kept until the purchase goes through, so a retry after a lost answer
  // repeats the same purchase instead of making a second one.
  const [purchaseKey, setPurchaseKey] = useState(newPurchaseKey);

  useEffect(function reenableAfterComingBackFromCheckout() {
    // "Back" from Stripe can restore this page as it was left, busy button
    // included.
    function onPageShow(event: PageTransitionEvent) {
      if (event.persisted) setIsLeaving(false);
    }
    window.addEventListener("pageshow", onPageShow);
    return () => window.removeEventListener("pageshow", onPageShow);
  }, []);

  async function confirm() {
    const outcome = await attemptPurchase(
      () =>
        buy.mutateAsync({
          data: {
            purchase_key: purchaseKey,
            price_credits: priceCredits,
            pay_with: payWith,
          },
        }),
      goToCheckout,
    );
    if (outcome === "failed") return;
    if (outcome === "checkout") {
      // The page is about to be replaced by Stripe's: keep the button busy.
      setIsLeaving(true);
      return;
    }
    setIsOpen(false);
    // Bought or refused: either way the offer on screen is stale.
    void queryClient.invalidateQueries({
      queryKey: getGetV2GetCopilotUsageQueryKey(),
    });
    if (outcome === "refused") return;
    setPurchaseKey(newPurchaseKey());
    if (outcome === "refund_due") return;
    // Credits may have paid for it: the balance shown elsewhere is stale too.
    void queryClient.invalidateQueries({
      queryKey: getGetV1GetUserCreditsQueryKey(),
    });
    if (onBought) onBought();
  }

  return {
    isOpen,
    open: () => setIsOpen(true),
    setIsOpen,
    confirm,
    isBuying: buy.isPending || isLeaving,
  };
}
