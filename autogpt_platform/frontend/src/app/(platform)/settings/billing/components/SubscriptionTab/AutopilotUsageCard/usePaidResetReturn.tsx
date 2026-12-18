"use client";

import { useEffect, useRef } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetCopilotUsageQueryKey,
  postV2ConfirmUsageReset,
} from "@/app/api/__generated__/endpoints/chat/chat";
import {
  CONFIRM_ATTEMPTS,
  CONFIRM_WAIT_MS,
  grantedMessage,
  LATE_REFRESH_WAITS,
  LATE_REFRESHES,
  PAID_RESET_SUPPORT_URL,
  takeReturnPath,
} from "@/app/(platform)/copilot/components/UsageLimits/PaidReset/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { formatExactReset } from "@/services/usageExperience/resetTime";

function pause(ms: number, signal: AbortSignal) {
  if (signal.aborted) return Promise.resolve();
  return new Promise<void>((resolve) => {
    function finish() {
      clearTimeout(timer);
      signal.removeEventListener("abort", finish);
      resolve();
    }

    const timer = setTimeout(finish, ms);
    signal.addEventListener("abort", finish, { once: true });
  });
}

async function confirmPayment(
  sessionId: string,
  waitMs: number,
  signal: AbortSignal,
) {
  for (let attempt = 0; attempt < CONFIRM_ATTEMPTS; attempt += 1) {
    if (attempt > 0) await pause(waitMs, signal);
    if (signal.aborted) return null;
    const response = await postV2ConfirmUsageReset(
      { session_id: sessionId },
      { signal },
    ).catch(() => null);
    if (response?.status === 200 && response.data.status !== "pending")
      return response.data;
  }
  return null;
}

async function reportReturn(
  sessionId: string,
  refreshUsage: () => Promise<void>,
  navigateBack: () => void,
  waitMs: number,
  signal: AbortSignal,
) {
  const result = await confirmPayment(sessionId, waitMs, signal);
  if (signal.aborted) return;
  if (result?.status === "refund_due") {
    toast({
      title: "Your payment needs a refund",
      description:
        "Your card was charged, but we couldn’t apply the reset. Contact support about your refund.",
      variant: "destructive",
      action: <a href={PAID_RESET_SUPPORT_URL}>Contact support</a>,
    });
  } else if (result?.status === "payment_reversed") {
    toast({
      title: "Your card payment was reversed",
      description: "Contact support if you have questions about the payment.",
      variant: "destructive",
      action: <a href={PAID_RESET_SUPPORT_URL}>Contact support</a>,
    });
  } else if (result?.status === "granted") {
    toast({
      title: "Your limits are reset",
      description: grantedMessage(formatExactReset(result.resets_at)),
    });
    await refreshUsage();
  } else {
    toast({
      title: "Confirming your payment",
      description: "We’re still checking your payment and usage reset.",
    });
    await refreshUsage();
  }
  if (signal.aborted) return;
  navigateBack();

  // Billing may stay mounted after the return query is removed. If so,
  // refresh the usage card for a settlement that comes in later.
  for (let refresh = 0; !result && refresh < LATE_REFRESHES; refresh += 1) {
    await pause(waitMs * LATE_REFRESH_WAITS, signal);
    if (signal.aborted) return;
    await refreshUsage();
  }
}

export function usePaidResetReturn(waitMs = CONFIRM_WAIT_MS) {
  const router = useRouter();
  const searchParams = useSearchParams();
  const queryClient = useQueryClient();
  const outcome = searchParams.get("usage_reset");
  const sessionId = searchParams.get("session_id");
  const handled = useRef<string | null>(null);
  const operation = useRef<AbortController | null>(null);

  useEffect(function stopPollingOnUnmount() {
    return () => {
      operation.current?.abort();
      handled.current = null;
    };
  }, []);

  useEffect(
    function handlePaidResetReturn() {
      if (!outcome) return;
      const checkoutReturn = sessionId ? `${outcome}:${sessionId}` : outcome;
      if (handled.current === checkoutReturn) return;
      handled.current = checkoutReturn;
      operation.current?.abort();

      function navigateBack() {
        router.replace(takeReturnPath() ?? "/settings/billing");
      }

      if (outcome === "success" && sessionId) {
        const controller = new AbortController();
        operation.current = controller;
        void reportReturn(
          sessionId,
          () =>
            queryClient.invalidateQueries({
              queryKey: getGetV2GetCopilotUsageQueryKey(),
            }),
          navigateBack,
          waitMs,
          controller.signal,
        );
        return;
      }
      if (outcome === "cancel") {
        toast({
          title: "Payment cancelled",
          description: "Your limits weren’t reset and nothing was charged.",
        });
      }
      navigateBack();
    },
    [outcome, sessionId, queryClient, router, waitMs],
  );
}
