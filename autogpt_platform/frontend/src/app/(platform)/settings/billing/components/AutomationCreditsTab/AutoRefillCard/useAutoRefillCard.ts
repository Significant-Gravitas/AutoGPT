"use client";

import { useEffect, useRef, useState } from "react";
import { v4 as uuidv4 } from "uuid";

import {
  postV1ConfigureAutoTopUp,
  useGetV1GetAutoTopUp,
  usePostV1ConfigureAutoTopUp,
} from "@/app/api/__generated__/endpoints/credits/credits";
import type { AutoTopUpConfig } from "@/app/api/__generated__/models/autoTopUpConfig";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

// How the backend words that it doesn't know yet whether the card was charged.
// That is no failure: the payment is credited if it went through.
const STILL_CONFIRMING = "still waiting to hear whether your card was charged";

export function useAutoRefillCard() {
  const {
    data: config,
    isLoading,
    refetch,
  } = useGetV1GetAutoTopUp({
    query: {
      select: (res) => {
        const raw = res.data as AutoTopUpConfig | undefined;
        if (!raw) return undefined;
        if (!raw.amount && !raw.threshold) return undefined;
        return raw;
      },
    },
  });

  const pendingSave = useRef<{ data: AutoTopUpConfig; key: string } | null>(
    null,
  );
  const { mutateAsync: configureAutoTopUp, isPending: isSaving } =
    usePostV1ConfigureAutoTopUp({
      mutation: {
        mutationFn: ({ data }) => {
          if (data.amount === 0) return postV1ConfigureAutoTopUp(data);
          const previous = pendingSave.current;
          const attempt =
            previous?.data.amount === data.amount &&
            previous.data.threshold === data.threshold
              ? previous
              : { data, key: uuidv4({}) };
          pendingSave.current = attempt;
          return postV1ConfigureAutoTopUp(data, {
            headers: { "Idempotency-Key": attempt.key },
          });
        },
      },
    });

  const isEnabled = Boolean(config && (config.amount || config.threshold));

  const [open, setOpen] = useState(false);
  const [threshold, setThreshold] = useState("");
  const [refillAmount, setRefillAmount] = useState("");
  const initializedForOpenRef = useRef(false);
  // `isSaving` disables the buttons only after a re-render, so both clicks of
  // a double-click would get through, and a save below the threshold charges
  // the card.
  const configuringRef = useRef(false);

  useEffect(() => {
    if (!open) {
      initializedForOpenRef.current = false;
      return;
    }
    // Wait for the config fetch to settle before locking in defaults —
    // otherwise opening the dialog mid-load would seed "5/5" and skip
    // re-hydration when saved config arrives moments later.
    if (isLoading) return;
    // Initialize once per open transition so background refetches (e.g. on
    // window focus) don't clobber the user's in-progress edits.
    if (initializedForOpenRef.current) return;
    initializedForOpenRef.current = true;
    // Backend minimum is $5 — pre-fill with the floor so the form is valid
    // by default and matches the "$5 minimum" copy in the empty state.
    const initial = pendingSave.current?.data ?? config;
    setThreshold(
      initial?.threshold ? (initial.threshold / 100).toString() : "5",
    );
    setRefillAmount(initial?.amount ? (initial.amount / 100).toString() : "5");
  }, [open, config, isLoading]);

  const thresholdValue = Number.parseFloat(threshold);
  const refillValue = Number.parseFloat(refillAmount);
  // Use Number.isFinite (not Number.isInteger) so legacy non-whole-dollar
  // values (e.g. $7.50 stored as 750 cents) don't permanently disable save.
  // Math.round(value * 100) below converts back to integer cents.
  const isValid =
    Number.isFinite(thresholdValue) &&
    thresholdValue >= 5 &&
    Number.isFinite(refillValue) &&
    refillValue >= 5 &&
    // Backend rejects refill < threshold with 422 — gate it client-side too.
    refillValue >= thresholdValue;

  // Sends the request unless one is already in flight, and frees the guard as
  // soon as it settles, when `isSaving` re-enables the buttons. A successful
  // request keeps its key until the caller has reloaded the settings and
  // closed the dialog: Save stays enabled during the reload, and a second
  // click there must reuse the key so the backend doesn't charge again.
  // Resolves to the attempt this request left in `pendingSave` (null when
  // there was none), or false when another request was already in flight.
  async function configureOnce(data: AutoTopUpConfig) {
    if (configuringRef.current) return false;
    configuringRef.current = true;
    try {
      await configureAutoTopUp({ data });
      // Off now, so saving again is a new save, even while this one reloads.
      if (!data.amount) pendingSave.current = null;
    } catch (error) {
      if (data.amount && error instanceof ApiError && error.status === 402) {
        pendingSave.current = null;
      }
      throw error;
    } finally {
      configuringRef.current = false;
    }
    return { attempt: pendingSave.current };
  }

  // A newer save may have put its own key in `pendingSave` while the settings
  // reloaded. Clearing that key would let a retry of the newer save, whose
  // response was lost, go out with a fresh key and charge the card again. A
  // newer save of the same values shares this attempt, so while one is in
  // flight its own caller releases the key, or a failure keeps it for a retry.
  function releaseAttempt(
    attempt: { data: AutoTopUpConfig; key: string } | null,
  ) {
    if (configuringRef.current) return;
    if (pendingSave.current === attempt) pendingSave.current = null;
  }

  async function save() {
    if (!isValid) return;
    try {
      const sent = await configureOnce({
        amount: Math.round(refillValue * 100),
        threshold: Math.round(thresholdValue * 100),
      });
      if (!sent) return;
      await refetch();
      releaseAttempt(sent.attempt);
      setOpen(false);
    } catch (error) {
      const stillConfirming =
        error instanceof Error && error.message.includes(STILL_CONFIRMING);
      toast({
        title: stillConfirming
          ? "Still checking your payment"
          : "Couldn't save auto top-up",
        description:
          error instanceof Error
            ? error.message
            : "Auto top-up settings weren't saved. Please try again.",
        variant: stillConfirming ? "info" : "destructive",
      });
    }
  }

  async function disable() {
    try {
      const sent = await configureOnce({ amount: 0, threshold: 0 });
      if (!sent) return;
      await refetch();
      releaseAttempt(sent.attempt);
      setOpen(false);
    } catch (error) {
      toast({
        title: "Couldn't disable auto top-up",
        description:
          error instanceof Error
            ? error.message
            : "Auto top-up couldn't be disabled. Please try again.",
        variant: "destructive",
      });
    }
  }

  return {
    config,
    isEnabled,
    isLoading,
    isSaving,
    open,
    setOpen,
    threshold,
    setThreshold,
    refillAmount,
    setRefillAmount,
    isValid,
    save: () => void save(),
    disable: () => void disable(),
  };
}
