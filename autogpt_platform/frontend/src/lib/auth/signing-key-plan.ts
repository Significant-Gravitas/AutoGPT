import type { Jwk } from "better-auth/plugins/jwt";

export const SIGNING_ALG = "RS256";

// The backend's JWK client won't look up a key ID it doesn't know for 30 s
// after each fetch of the key set (PyJWT's refresh cooldown). A new key is
// published this long before it signs, so any fetch in that window includes it.
export const ACTIVATION_DELAY_MS = 5 * 60 * 1000;

// With rotation on, the next key is made this long before the current one
// expires, which leaves its activation delay well inside the current key's life.
export const SUCCESSOR_LEAD_MS = 24 * 60 * 60 * 1000;

interface Retirement {
  key: Jwk;
  expiresAt: Date;
}

/**
 * Rows saved before the jwks table had an `alg` column have none, and Better
 * Auth reads a missing one as the configured algorithm. Once that is RS256,
 * an EC key would be read as RSA, so take the algorithm from the key itself.
 */
export function withAlgorithm(key: Jwk): Jwk {
  if (key.alg) return key;
  const found = algorithmOf(key.publicKey);
  return found ? { ...key, ...found } : key;
}

export function isLive(key: Jwk, at: Date) {
  return !key.expiresAt || key.expiresAt > at;
}

/** When a key starts signing: at once, unless an older key could still sign. */
export function activatesAt(key: Jwk, keys: Jwk[]) {
  const replacesASigner = keys.some(
    (other) =>
      other.id !== key.id &&
      other.createdAt < key.createdAt &&
      isLive(other, key.createdAt),
  );
  return replacesASigner
    ? new Date(key.createdAt.getTime() + ACTIVATION_DELAY_MS)
    : key.createdAt;
}

export function needsNewKey(keys: Jwk[], now: Date) {
  const current = currentKey(keys, now);
  if (!current) return true;
  if (!current.expiresAt) return false;
  return current.expiresAt.getTime() - now.getTime() <= SUCCESSOR_LEAD_MS;
}

/**
 * Keys of any other algorithm stop signing when the current key starts, and
 * stay published for the grace period after that.
 */
export function retirements(keys: Jwk[], now: Date): Retirement[] {
  const current = currentKey(keys, now);
  if (!current) return [];
  const activeAt = activatesAt(current, keys);
  const expiresAt = activeAt > now ? activeAt : now;
  return keys
    .filter(
      (key) =>
        key.alg !== SIGNING_ALG &&
        isLive(key, now) &&
        // Already set to retire then: done, which lets rotationDue settle.
        key.expiresAt?.getTime() !== expiresAt.getTime(),
    )
    .map((key) => ({ key, expiresAt }));
}

export function rotationDue(keys: Jwk[], now: Date) {
  return needsNewKey(keys, now) || retirements(keys, now).length > 0;
}

/**
 * The keys as Better Auth should see them. A key that hasn't started signing
 * is shown as expired at its creation: Better Auth never signs with an expired
 * key, but keeps publishing it for the grace period.
 *
 * A key only waits while another can sign in its place. If the key before it
 * expires first (a rotation that ran late), it signs at once rather than
 * leave nothing to sign with.
 */
export function forBetterAuth(keys: Jwk[], now: Date): Jwk[] {
  const waiting = keys.filter((key) => activatesAt(key, keys) > now);
  const signers = keys.filter(
    (key) => isLive(key, now) && !waiting.includes(key),
  );
  if (signers.length === 0) return keys;
  return keys.map((key) =>
    waiting.includes(key) ? { ...key, expiresAt: key.createdAt } : key,
  );
}

function currentKey(keys: Jwk[], now: Date) {
  return keys
    .filter((key) => key.alg === SIGNING_ALG && isLive(key, now))
    .sort((a, b) => b.createdAt.getTime() - a.createdAt.getTime())[0];
}

// Covers every key type Better Auth makes (its algorithms are EdDSA, ES256,
// ES512, PS256 and RS256; an RSA key is read as RS256), so any stored key.
function algorithmOf(publicKey: string): Pick<Jwk, "alg" | "crv"> | null {
  let jwk: { kty?: unknown; crv?: unknown };
  try {
    jwk = JSON.parse(publicKey);
  } catch {
    return null;
  }
  if (jwk.kty === "RSA") return { alg: "RS256" };
  if (jwk.kty === "EC" && jwk.crv === "P-256") {
    return { alg: "ES256", crv: "P-256" };
  }
  if (jwk.kty === "EC" && jwk.crv === "P-521") {
    return { alg: "ES512", crv: "P-521" };
  }
  if (jwk.kty === "OKP" && jwk.crv === "Ed25519") {
    return { alg: "EdDSA", crv: "Ed25519" };
  }
  return null;
}
