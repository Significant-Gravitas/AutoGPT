import { useSyncExternalStore } from "react";

import type { PromptLink } from "./helpers";

// A prompt link waits here until Home is on screen: the link can arrive
// before sign-in, before the plan check, or while the app is still starting.
interface PromptDraft extends Omit<PromptLink, "dictate"> {
  dictationExpiresAt?: number;
}

export interface HeldPrompt extends PromptDraft {
  id: number;
  /** When it arrived, so Home only trusts a team list fetched since. */
  at: number;
}

let held: HeldPrompt | null = null;
let lastID = 0;
let lastDictationID: number | undefined;
const listeners = new Set<() => void>();

function notify() {
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function holdPrompt(link: PromptDraft) {
  lastID += 1;
  held = { ...link, id: lastID, at: Date.now() };
  notify();
}

/** Once sent, and at sign-out, so it never comes back. */
export function releaseHeldPrompt(id?: number) {
  if (!held || (id !== undefined && held.id !== id)) return;
  held = null;
  notify();
}

export function useHeldPrompt() {
  return useSyncExternalStore(subscribe, getHeldPrompt);
}

export function getHeldPrompt() {
  return held;
}

export function takeHeldDictation(id: number) {
  if (!held?.dictationExpiresAt || held.id !== id || lastDictationID === id) return undefined;
  lastDictationID = id;
  return Date.now() < held.dictationExpiresAt ? held.dictationExpiresAt : undefined;
}
