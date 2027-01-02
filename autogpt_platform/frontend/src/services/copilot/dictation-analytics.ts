// Composer dictation recovery. Capture is best-effort — a blocked analytics
// host must never interrupt someone mid-recording.

import { captureIfLoaded } from "@/services/analytics/capture-if-loaded";
import {
  DictationEvent,
  type EventName,
} from "@/services/analytics/posthog-events";
import posthog from "posthog-js";

type DictationEventName = EventName<typeof DictationEvent>;

export function trackDictation(event: DictationEventName) {
  try {
    captureIfLoaded(posthog, event);
  } catch {
    // Analytics is never worth a broken recording.
  }
}
