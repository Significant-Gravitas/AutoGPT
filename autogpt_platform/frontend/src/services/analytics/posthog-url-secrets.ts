import { redactURLSecrets } from "@/lib/url-secrets";
import type {
  BeforeSendFn,
  CaptureResult,
  PostHogInterface,
  Properties,
} from "posthog-js";

// posthog-js keeps the page a visitor first landed on, and the page before
// it, as `u` and `r` under this key, and sends both with every feature flag
// request, which no before_send hook sees. It restores them from storage as
// it starts, and writes them while capturing an event, just before
// before_send runs.
const STORED_LANDING = "$initial_person_info";
// Deeper than any event posthog-js or the app builds.
const MAX_DEPTH = 32;

type LandingStore = Pick<PostHogInterface, "get_property" | "on" | "register">;

/**
 * PostHog `before_send` hook: masks the secrets a URL carries (a reset link's
 * token, a one-time code, an address or password a form put in its URL) in
 * every property of the event, its person properties and initial-URL ones
 * included, wherever they appear: `$current_url`, `$referrer`,
 * `$initial_current_url`, an element's `attr__href`, and the page URLs that
 * key a heatmap's data. The rest of each URL is kept (url-secrets.ts). A
 * replay's recording is masked as it is recorded (posthog-replay-masking.ts),
 * so it is passed on as it is.
 */
export function scrubURLSecrets(
  event: CaptureResult | null,
): CaptureResult | null {
  if (!event) return event;
  const { $snapshot_data: snapshot, ...properties } = event.properties;
  const scrubbed: CaptureResult = {
    ...event,
    properties: scrub(properties) as Properties,
  };
  if (snapshot !== undefined) scrubbed.properties.$snapshot_data = snapshot;
  if (event.$set) scrubbed.$set = scrub(event.$set) as Properties;
  if (event.$set_once) {
    scrubbed.$set_once = scrub(event.$set_once) as Properties;
  }
  return scrubbed;
}

/**
 * PostHog's `loaded` callback: masks the landing it restored from an earlier
 * visit before its first flag request reads it, and again as each later flag
 * request is about to read it.
 */
export function maskStoredLandingBeforeFlags(instance: LandingStore) {
  maskStoredLanding(instance);
  instance.on("featureFlagsReloading", () => maskStoredLanding(instance));
}

/**
 * A `before_send` step that masks the landing posthog-js has just stored, and
 * passes the event on as it is, so the stored copy is never left as it was:
 * a flag request posthog-js queues behind one in flight is sent without
 * `featureFlagsReloading`. It goes first, as a step that drops the event ends
 * the chain.
 */
export function maskStoredLandingOnCapture(
  instance: LandingStore,
): BeforeSendFn {
  return (event) => {
    maskStoredLanding(instance);
    return event;
  };
}

/** Rewrites the landing posthog-js keeps, with the secrets in it masked. */
export function maskStoredLanding(instance: LandingStore) {
  try {
    const landing: unknown = instance.get_property(STORED_LANDING);
    if (typeof landing !== "object" || landing === null) return;
    const { u, r } = landing as { u?: unknown; r?: unknown };
    const url = typeof u === "string" ? redactURLSecrets(u) : u;
    const referrer = typeof r === "string" ? redactURLSecrets(r) : r;
    if (url === u && referrer === r) return;
    instance.register({
      [STORED_LANDING]: { ...landing, u: url, r: referrer },
    });
  } catch {
    // Analytics must never break the page; events are still masked.
  }
}

function scrub(value: unknown, depth = 0): unknown {
  if (typeof value === "string") return redactURLSecrets(value);
  if (depth >= MAX_DEPTH || typeof value !== "object" || value === null) {
    return value;
  }
  if (Array.isArray(value)) return value.map((item) => scrub(item, depth + 1));
  if (!isPlainObject(value)) return value;
  // Two URLs that mask to one key are the same page, so their values are
  // joined: a heatmap's click lists would otherwise keep only the last.
  const scrubbed = new Map<string, unknown>();
  for (const [name, item] of Object.entries(value)) {
    const key = redactURLSecrets(name);
    const masked = scrub(item, depth + 1);
    const taken = scrubbed.get(key);
    if (Array.isArray(taken) && Array.isArray(masked)) {
      for (const entry of masked) taken.push(entry);
    } else {
      scrubbed.set(key, masked);
    }
  }
  return Object.fromEntries(scrubbed);
}

function isPlainObject(value: object) {
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}
