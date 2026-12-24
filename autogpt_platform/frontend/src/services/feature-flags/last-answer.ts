import type { getFeatureFlagsResponse } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags";
import { FrontendFlag as Flag } from "@/app/api/__generated__/models/frontendFlag";

// The flags whose last answer stands while the flag service has none. Only
// organizations: read as off, they would close the one someone is working in
// and move new work out of the team it was meant for. The others fail closed.
const KEPT_FLAGS: string[] = [Flag.SHOW_ORG_SETTINGS];

export type FlagsResponse = getFeatureFlagsResponse & {
  // The flags this answer left out, carried over from the one before it.
  kept?: string[];
};

/**
 * `next`, with the kept flags it leaves out carried over from `previous`, the
 * same account's last answer. Marked, so they are still asked for again.
 */
export function withLastAnswer(
  next: getFeatureFlagsResponse,
  previous: FlagsResponse | undefined,
): FlagsResponse {
  if (next.status !== 200 || !next.data.configured) return next;
  if (previous?.status !== 200) return next;
  const answered: Record<string, unknown> = next.data.flags;
  const last: Record<string, unknown> = previous.data.flags;
  const kept = KEPT_FLAGS.filter((key) => !(key in answered) && key in last);
  if (kept.length === 0) return next;
  const flags = {
    ...next.data.flags,
    ...Object.fromEntries(kept.map((key) => [key, last[key]])),
  };
  return { ...next, data: { ...next.data, flags }, kept };
}

/** One flag in the stored answer, and whether the service has answered it. */
export function readFlag(response: FlagsResponse | undefined, key: string) {
  if (response?.status !== 200) return { value: undefined, resolved: false };
  const flags: Record<string, unknown> = response.data.flags;
  // A flag left out has no answer yet, so it resolves only with no vendor to wait
  // for; one answered null has no definition there, so its default stands.
  return {
    value: flags[key],
    resolved: key in flags || !response.data.configured,
  };
}

/** Whether the service should be asked again for the flag. */
export function isUnanswered(response: FlagsResponse | undefined, key: string) {
  if (response?.status !== 200) return false;
  return !readFlag(response, key).resolved || !!response.kept?.includes(key);
}
