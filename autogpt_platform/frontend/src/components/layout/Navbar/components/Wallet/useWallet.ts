"use client";

import { AGPT_CONFETTI_COLORS } from "@/components/molecules/Confetti/Confetti";
import useCredits from "@/hooks/useCredits";
import {
  OnboardingStep,
  WebSocketNotification,
} from "@/lib/autogpt-server-api";
import { useBackendAPI } from "@/lib/autogpt-server-api/context";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { useOnboarding } from "@/providers/onboarding/onboarding-provider";
import { useActiveOrgWallet } from "@/services/org-team/useActiveOrgWallet";
import confetti, { type Options as ConfettiOptions } from "canvas-confetti";
import { useEffect, useRef, useState } from "react";
import { getTaskGroups } from "./helpers";
import { useRefreshBalanceOnSpend } from "./useRefreshBalanceOnSpend";

export function useWallet() {
  const { state, updateState, refreshState } = useOnboarding();
  const api = useBackendAPI();
  const identityKey = useAuthStore((store) => store.user?.id ?? null);
  const { credits, isCreditsForbidden, formatCredits, fetchCredits } =
    useCredits({
      identityKey,
      fetchInitialCredits: identityKey !== null,
    });
  const { isTeamOrg } = useActiveOrgWallet();

  const groups = getTaskGroups(state);

  const [prevCredits, setPrevCredits] = useState<number | null>(credits);
  const [flash, setFlash] = useState(false);
  const [walletOpen, setWalletOpen] = useState(false);
  const [topUpOpen, setTopUpOpen] = useState(false);
  const [explainerOpen, setExplainerOpen] = useState(false);
  const [stateIdentityKey, setStateIdentityKey] = useState(identityKey);

  const walletRef = useRef<HTMLButtonElement | null>(null);
  const flashTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    if (flashTimer.current !== null) {
      clearTimeout(flashTimer.current);
      flashTimer.current = null;
    }
    setStateIdentityKey(identityKey);
    setPrevCredits(null);
    setFlash(false);
    setWalletOpen(false);
    setTopUpOpen(false);
    setExplainerOpen(false);
  }, [identityKey]);

  const totalCount = groups.reduce((acc, group) => acc + group.tasks.length, 0);

  // Total completed task count across all groups
  const completedCount = state
    ? groups.reduce(
        (acc, group) =>
          acc +
          group.tasks.filter((task) => state.completedSteps?.includes(task.id))
            .length,
        0,
      )
    : null;

  async function onWalletOpen() {
    if (!state?.walletShown) {
      updateState({ walletShown: true });
    }
    // Refresh credits when the wallet is opened
    fetchCredits();
    // A payout made before this page subscribed sent its notice to no one.
    if (state?.heldRewards?.length) refreshState();
  }

  function onAddCredits() {
    setWalletOpen(false);
    setTopUpOpen(true);
  }

  function onTopUpClose() {
    setTopUpOpen(false);
    requestAnimationFrame(() => walletRef.current?.focus());
  }

  function onOpenExplainer() {
    setWalletOpen(false);
    setExplainerOpen(true);
  }

  // The explainer opens from a button inside the popover, which is gone by
  // the time it closes, so focus is sent back to the wallet button the way
  // the top-up dialog does.
  function onExplainerOpenChange(open: boolean) {
    setExplainerOpen(open);
    if (!open) requestAnimationFrame(() => walletRef.current?.focus());
  }

  // React to onboarding notifications emitted by the provider
  function handleNotification(notification: WebSocketNotification) {
    if (
      notification.type !== "onboarding" ||
      (notification.event !== "step_completed" &&
        notification.event !== "reward_granted")
    ) {
      return;
    }

    // Always refresh credits when any onboarding step completes
    fetchCredits();

    // Celebrated when it is paid, which a `reward_granted` notice says.
    if (notification.event === "step_completed" && notification.reward_held) {
      return;
    }

    // Only trigger confetti for tasks that are in displayed groups
    if (!walletRef.current) {
      return;
    }
    const taskIds = groups
      .flatMap((group) => group.tasks)
      .map((task) => task.id);
    if (!taskIds.includes(notification.step as OnboardingStep)) {
      return;
    }

    const rect = walletRef.current.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) {
      return;
    }

    const origin = {
      x: (rect.left + rect.width / 2) / window.innerWidth,
      y: (rect.top + rect.height / 2) / window.innerHeight,
    };
    const shared: ConfettiOptions = {
      particleCount: 50,
      spread: 70,
      shapes: ["square"],
      scalar: 1.2,
      startVelocity: 20,
      gravity: 0.6,
      decay: 0.92,
      ticks: 100,
      colors: AGPT_CONFETTI_COLORS,
      origin,
    };
    confetti({ ...shared, angle: 45 });
    confetti({ ...shared, angle: 135 });
  }

  // `handleNotification` is a fresh closure on every render. Route the listener
  // through a ref, refreshed after each render, so the subscription below stays
  // mounted for the lifetime of the hook instead of tearing down and
  // reconnecting each time.
  const notificationRef = useRef(handleNotification);

  useEffect(() => {
    notificationRef.current = handleNotification;
  });

  // WebSocket setup for onboarding notifications
  useEffect(() => {
    const detachMessage = api.onWebSocketMessage(
      "notification",
      (notification) => notificationRef.current(notification),
    );

    api.connectWebSocket();

    return () => {
      detachMessage();
    };
  }, [api]);

  useRefreshBalanceOnSpend(fetchCredits);

  // Wallet flash on credits change
  useEffect(() => {
    if (stateIdentityKey !== identityKey) {
      return;
    }
    if (credits === prevCredits) {
      return;
    }
    setPrevCredits(credits);
    if (prevCredits === null) {
      return;
    }
    setFlash(true);
    if (flashTimer.current !== null) {
      clearTimeout(flashTimer.current);
    }
    flashTimer.current = setTimeout(() => {
      flashTimer.current = null;
      setFlash(false);
    }, 300);
  }, [credits, identityKey, prevCredits, stateIdentityKey]);

  const isCurrentIdentity = stateIdentityKey === identityKey;

  useEffect(() => {
    return () => {
      if (flashTimer.current !== null) {
        clearTimeout(flashTimer.current);
        flashTimer.current = null;
      }
    };
  }, []);

  return {
    state,
    groups,
    credits,
    // In a team organization, members without billing rights can't read the
    // wallet: they get a note instead of a balance, not a missing wallet.
    isCreditsForbidden: Boolean(isCreditsForbidden),
    isTeamOrg,
    formatCredits,
    flash: isCurrentIdentity ? flash : false,
    walletOpen: isCurrentIdentity ? walletOpen : false,
    setWalletOpen,
    onWalletOpen,
    walletRef,
    completedCount,
    totalCount,
    topUpOpen: isCurrentIdentity ? topUpOpen : false,
    onAddCredits,
    onTopUpClose,
    explainerOpen: isCurrentIdentity ? explainerOpen : false,
    onOpenExplainer,
    onExplainerOpenChange,
  };
}
