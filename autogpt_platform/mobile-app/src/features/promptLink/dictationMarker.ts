import { File, Paths } from "expo-file-system";

// Only the app's own Start Dictation action may start the microphone. Any
// app or web page can open the prompt link, but only the app can write to
// its own Documents folder: the action leaves this marker (a time in ms)
// just before it opens the link. `plugins/app-intents/swift/PromptLink.swift`
// writes it.
const MARKER_NAME = "shortcut-dictation.marker";
export const MARKER_MAX_AGE_MS = 10_000;
// The phone's clock can step back a little between the write and the read.
const CLOCK_SLACK_MS = 1_000;

/** True when the action asked moments ago. The marker is spent either way. */
export function takeDictationMarker(now = Date.now()) {
  let marker: File;
  try {
    marker = new File(Paths.document, MARKER_NAME);
    if (!marker.exists) return false;
  } catch {
    return false;
  }
  try {
    const at = Number(marker.textSync().trim());
    const age = now - at;
    return Number.isFinite(at) && age >= -CLOCK_SLACK_MS && age <= MARKER_MAX_AGE_MS;
  } catch {
    return false;
  } finally {
    try {
      marker.delete();
    } catch {
      // Already gone.
    }
  }
}
