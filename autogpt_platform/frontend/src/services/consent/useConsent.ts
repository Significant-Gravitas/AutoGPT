"use client";

import { environment } from "@/services/environment";
import { useSyncExternalStore } from "react";
import {
  getConsent,
  getConsentManagerStatus,
  isConsentAnswerPending,
  isConsentManagerConfigured,
  isSameConsent,
  NO_CONSENT,
  subscribeToConsent,
  subscribeToConsentAnswerPending,
  subscribeToConsentManagerStatus,
  type ConsentManagerStatus,
  type ConsentState,
} from "./consent";
import { isGlobalPrivacyControlOn } from "./global-privacy-control";

let snapshot: ConsentState = NO_CONSENT;

// useSyncExternalStore needs the same object back while nothing changed.
function getSnapshot(): ConsentState {
  const next = getConsent();
  if (!isSameConsent(snapshot, next)) snapshot = next;
  return snapshot;
}

function getServerSnapshot(): ConsentState {
  return NO_CONSENT;
}

/** Current consent; re-renders when the visitor answers or changes the banner. */
export function useConsent() {
  return useSyncExternalStore(
    subscribeToConsent,
    getSnapshot,
    getServerSnapshot,
  );
}

/** Whether the consent dialog can be opened; see getConsentManagerStatus. */
export function useConsentManagerStatus() {
  return useSyncExternalStore(
    subscribeToConsentManagerStatus,
    getConsentManagerStatus,
    (): ConsentManagerStatus => "loading",
  );
}

/** Whether the visitor's answer is still to come; see isConsentAnswerPending. */
export function useConsentAnswerPending() {
  return useSyncExternalStore(
    subscribeToConsentAnswerPending,
    isConsentAnswerPending,
    () => true,
  );
}

/**
 * isConsentManagerConfigured, for rendering. The server can't see a
 * Playwright build's Cookiebot cookie (pw-cookiebot.ts), so hydration takes
 * the build's own answer and the browser's follows; any other build gives
 * the same answer on both.
 */
export function useConsentManagerConfigured() {
  return useSyncExternalStore(
    subscribeToNothing,
    isConsentManagerConfigured,
    isConsentManagerBuiltIn,
  );
}

/**
 * Whether the browser has Global Privacy Control on, for rendering. The
 * server can't tell, so hydration renders it off and the browser's follows.
 */
export function useGlobalPrivacyControl() {
  return useSyncExternalStore(
    subscribeToNothing,
    isGlobalPrivacyControlOn,
    () => false,
  );
}

function isConsentManagerBuiltIn(): boolean {
  return Boolean(environment.getCookiebotCBID());
}

// Neither answer changes while the page is open.
function subscribeToNothing(): () => void {
  return () => {};
}
