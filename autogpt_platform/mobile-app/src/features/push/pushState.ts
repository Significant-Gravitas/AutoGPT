import * as SecureStore from "expo-secure-store";

const ASKED_KEY = "autogpt.pushAsked";
const PREVIEWS_KEY = "autogpt.pushPreviews";
const OFF_KEY = "autogpt.pushOff";
const REMOVAL_PENDING_KEY = "autogpt.pushRemovalPending";

// Choices the store refused to write, held until the app restarts.
const unsaved = new Map<string, string>();

export function hasAskedForPush() {
  return read(ASKED_KEY) === "true";
}

export function markAskedForPush() {
  save(ASKED_KEY, true);
}

export function showPreviews() {
  return read(PREVIEWS_KEY) !== "false";
}

export function saveShowPreviews(value: boolean) {
  save(PREVIEWS_KEY, value);
}

/** The user's own switch in Settings, apart from the system's permission. */
export function isPushOff() {
  return read(OFF_KEY) === "true";
}

export function savePushOff(value: boolean) {
  save(OFF_KEY, value);
}

/** Push was turned off but the server hasn't yet dropped this phone. */
export function isRemovalPending() {
  return read(REMOVAL_PENDING_KEY) === "true";
}

export function saveRemovalPending(value: boolean) {
  save(REMOVAL_PENDING_KEY, value);
}

function read(key: string) {
  const value = unsaved.get(key);
  if (value !== undefined) return value;
  try {
    return SecureStore.getItem(key);
  } catch {
    return null;
  }
}

function save(key: string, value: boolean) {
  try {
    SecureStore.setItem(key, String(value));
    unsaved.delete(key);
  } catch {
    unsaved.set(key, String(value));
  }
}
