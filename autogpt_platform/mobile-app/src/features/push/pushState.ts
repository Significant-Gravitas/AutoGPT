import * as SecureStore from "expo-secure-store";

const ASKED_KEY = "autogpt.pushAsked";
const PREVIEWS_KEY = "autogpt.pushPreviews";
const OFF_KEY = "autogpt.pushOff";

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

function read(key: string) {
  try {
    return SecureStore.getItem(key);
  } catch {
    return null;
  }
}

function save(key: string, value: boolean) {
  try {
    SecureStore.setItem(key, String(value));
  } catch {
    // A choice that can't be saved holds until the app restarts.
  }
}
