import { ShareIntentModule } from "expo-share-intent";

/**
 * The share module is missing from Expo Go and from builds made before it was
 * added, and the share hook then stays off. Read when called, so a test can
 * stand in for either kind of build.
 */
export function canReceiveShares() {
  return ShareIntentModule != null;
}

export function shareIntentOptions() {
  // Kept until the sheet is done with it, through a sign-in in the browser.
  return { disabled: !canReceiveShares(), resetOnBackground: false };
}
