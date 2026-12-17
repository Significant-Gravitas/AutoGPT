import * as Crypto from "expo-crypto";
import * as SecureStore from "expo-secure-store";

import { MARKER_MAX_AGE_MS } from "@/features/promptLink/dictationMarker";

// Any app or web page can open `autogpt-app://prompt?dictate=1`, so the
// widget's Ask Otto link carries a pass only the app and its widget know.
// The app keeps the pass in the key store and puts it in the widget's
// snapshot. A link with it starts the microphone once: the pass is replaced
// at once, and the next snapshot carries the new one.
const STORE_KEY = "home-widget-ask-token";

function read() {
  try {
    return SecureStore.getItem(STORE_KEY);
  } catch {
    return null;
  }
}

/** Replaces the pass, so the one given out stops working. */
export function rotateAskToken() {
  try {
    const token = Crypto.randomUUID();
    SecureStore.setItem(STORE_KEY, token);
    return token;
  } catch {
    // A locked key store: the widget opens the composer without the microphone.
    return null;
  }
}

/** The pass for the next snapshot: the one already given out, or a new one. */
export function currentAskToken() {
  return read() ?? rotateAskToken();
}

/** When the link's pass is the one given out, when listening may start until. */
export function takeAskToken(token: string, now = Date.now()) {
  const stored = read();
  if (!stored || stored !== token) return undefined;
  // A pass that can't be spent could be used again, so it starts nothing.
  if (rotateAskToken() === null) return undefined;
  return now + MARKER_MAX_AGE_MS;
}
