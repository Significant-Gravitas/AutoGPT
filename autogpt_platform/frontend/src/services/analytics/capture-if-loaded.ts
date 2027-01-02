import type { PostHog } from "posthog-js";

// posthog-js logs a console error for a capture before its init, which is
// every capture where PostHog is off. Such an event goes nowhere either way,
// so it is dropped here without one.
export function captureIfLoaded(
  client: PostHog | undefined,
  ...args: Parameters<PostHog["capture"]>
) {
  if (!client || client.__loaded === false) return;
  return client.capture(...args);
}
