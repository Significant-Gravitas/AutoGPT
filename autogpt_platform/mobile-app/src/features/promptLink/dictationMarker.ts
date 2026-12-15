import { File, Paths } from "expo-file-system";

// Only the app's own Start Dictation action may start the microphone. Any
// The action writes its link's token and timestamp in the app's Documents folder.
const MARKER_NAME = "shortcut-dictation.marker";
export const MARKER_MAX_AGE_MS = 10_000;
// The phone's clock can step back a little between the write and the read.
const CLOCK_SLACK_MS = 1_000;

export function takeDictationMarker(token: string, now = Date.now()) {
  try {
    const marker = new File(Paths.document, MARKER_NAME);
    if (!marker.exists) return false;
    const [expected, timestamp] = marker.textSync().split("\n");
    if (!expected || expected !== token) return false;
    marker.delete();
    const age = now - Number(timestamp);
    return !!timestamp && age >= -CLOCK_SLACK_MS && age <= MARKER_MAX_AGE_MS;
  } catch {
    return false;
  }
}
