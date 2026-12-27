// Which of an account's API keys a journey made, so that a sweep on an
// account it reuses revokes those and never a person's own.
// createKeyInSettings (external-api.ts) names a key "Journey <role>
// <uniqueStamp()>", the stamp being Date.now() and 6 hex digits; a key a
// person named "Journey …" by hand doesn't end in one.
const JOURNEY_KEY_NAME = /^Journey .+ \d{13}-[0-9a-f]{6}$/;

export function isJourneyKeyName(name: string) {
  return JOURNEY_KEY_NAME.test(name);
}

/** An API key as the app's list of keys gives it. */
export interface ListedKey {
  id: string;
  name: string;
  status: string;
  created_at: string;
}

/**
 * The keys an earlier run left live: active, named by a journey, and made
 * more than `olderThanMs` before `now`. Those of tests running beside this
 * one on the same account are newer, so they keep working.
 */
export function leftoverJourneyKeys(
  keys: ListedKey[],
  now: number,
  olderThanMs: number,
) {
  return keys.filter(
    (key) =>
      key.status === "ACTIVE" &&
      isJourneyKeyName(key.name) &&
      Date.parse(key.created_at) < now - olderThanMs,
  );
}
