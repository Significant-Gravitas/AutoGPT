import type { GenericEndpointContext } from "@better-auth/core";
import { runWithAdapter } from "@better-auth/core/context";
import * as Sentry from "@sentry/nextjs";
import { APIError } from "better-auth/api";
import { createJwk, type Jwk, type JwtOptions } from "better-auth/plugins/jwt";
import { runAfterResponse } from "./background-tasks";
import { withSigningKeyLock } from "./signing-key-lock";
import {
  forBetterAuth,
  isLive,
  needsNewKey,
  retirements,
  rotationDue,
  SIGNING_ALG,
  withAlgorithm,
} from "./signing-key-plan";

// RSA-3072 meets CNSA 1.0, the interim suite NSA's December 2026 advisory
// points to until ML-DSA, which Better Auth and PyJWT don't support yet. The
// advisory asks to move off 256-bit elliptic curves such as P-256.
const MODULUS_LENGTH = 3072;

// Tokens last an hour (auth.ts). A key that has stopped signing stays
// published this long, so every token it signed verifies until it expires.
const RETIRED_KEY_GRACE_SECONDS = 24 * 60 * 60;

// No key signs for more than 90 days; the next one is published a day ahead.
const ROTATION_INTERVAL_SECONDS = 90 * 24 * 60 * 60;

// After a failed rotation, keep signing with the keys there are and try again
// this much later rather than on every request.
const RETRY_DELAY_MS = 60 * 1000;

// What a new key looks like. The rotation makes keys with these alone, so its
// writes skip the refusal below.
const KEY_OPTIONS = {
  jwks: {
    keyPairConfig: { alg: SIGNING_ALG, modulusLength: MODULUS_LENGTH },
    rotationInterval: ROTATION_INTERVAL_SECONDS,
    gracePeriod: RETIRED_KEY_GRACE_SECONDS,
  },
} satisfies JwtOptions;

/**
 * The jwt plugin's key options, shared by auth.ts and mintServiceToken so user
 * and service tokens always sign with the same key.
 */
export const SIGNING_KEY_OPTIONS = {
  ...KEY_OPTIONS,
  adapter: {
    getJwks: readSigningKeys,
    createJwk: refuseKeyOutsideRotation,
  },
} satisfies JwtOptions;

// Per copy of this module: a production build loads it more than once (see
// auth-db-pool.ts). Copies may each start a rotation; the advisory lock still
// lets only one make or retire keys at a time.
let rotation: Promise<Jwk[] | null> | null = null;
let retryAfter = 0;

/**
 * Better Auth reads every signing key through this, for signing and for the
 * published key set alike. It makes and retires keys first when they are due,
 * so the switch to a new algorithm, and each later rotation, happen on their
 * own.
 */
export async function readSigningKeys(
  ctx: GenericEndpointContext,
): Promise<Jwk[]> {
  const keys = await loadKeys(ctx);
  const readAt = new Date();
  const current = forBetterAuth(keys, readAt);
  if (!rotationDue(keys, readAt)) return current;

  if (canSign(current, readAt)) {
    // A key can sign, so no request waits on the lock: the rotation finishes
    // after the response, and a later read sees what it did.
    runAfterResponse(rotateOnce(ctx, true));
    return current;
  }
  // Nothing can sign, so this request needs the rotation.
  const rotated = await rotateOnce(ctx, false);
  // Read the clock again: a key the rotation just made can only be live from
  // its own creation, which is after `readAt`.
  return forBetterAuth(rotated ?? keys, new Date());
}

/** Settles when a rotation this copy of the module started has finished. */
export function settledRotation() {
  return rotation ?? Promise.resolve(null);
}

/**
 * Better Auth makes a key itself when it finds none to sign with, or none at
 * all to publish. Every process would do that at once, outside the lock, so
 * refuse: the request fails and is retried, and only the rotation makes keys.
 * Keys that can no longer sign stay published meanwhile.
 */
async function refuseKeyOutsideRotation(): Promise<Jwk> {
  throw new APIError("SERVICE_UNAVAILABLE", {
    code: "SIGNING_KEY_UNAVAILABLE",
    message: "Signing in is temporarily unavailable. Try again shortly.",
  });
}

function canSign(keys: Jwk[], at: Date) {
  return keys.some((key) => isLive(key, at));
}

// The retry delay only spares the database while a key can still sign; with
// none, every request needs the rotation, so it tries again at once.
function rotateOnce(ctx: GenericEndpointContext, hasSigner: boolean) {
  if (hasSigner && Date.now() < retryAfter) return Promise.resolve(null);
  rotation ??= rotate(ctx)
    .catch((error: unknown) => {
      retryAfter = Date.now() + RETRY_DELAY_MS;
      console.warn("Signing key rotation failed; it will be tried again.");
      Sentry.captureException(error, {
        tags: { context: "auth-signing-key-rotation" },
      });
      return null;
    })
    .finally(() => {
      rotation = null;
    });
  return rotation;
}

// Outside any transaction the request is in, so a rollback there can't undo
// a key that other processes may already be publishing.
function rotate(ctx: GenericEndpointContext) {
  return withSigningKeyLock(async () => {
    const keys: Jwk[] = await runWithAdapter(ctx.context.adapter, () =>
      replaceKeys(ctx),
    );
    return keys;
  });
}

async function replaceKeys(ctx: GenericEndpointContext) {
  let keys = await loadKeys(ctx);
  if (needsNewKey(keys, new Date())) {
    await createJwk(ctx, KEY_OPTIONS);
    keys = await loadKeys(ctx);
  }
  for (const { key, expiresAt } of retirements(keys, new Date())) {
    await ctx.context.adapter.update({
      model: "jwks",
      where: [{ field: "id", value: key.id }],
      update: {
        expiresAt,
        ...(key.alg ? { alg: key.alg } : {}),
        ...(key.crv ? { crv: key.crv } : {}),
      },
    });
  }
  return loadKeys(ctx);
}

async function loadKeys(ctx: GenericEndpointContext) {
  const rows = await ctx.context.adapter.findMany<Jwk>({ model: "jwks" });
  return rows.map(withAlgorithm);
}
