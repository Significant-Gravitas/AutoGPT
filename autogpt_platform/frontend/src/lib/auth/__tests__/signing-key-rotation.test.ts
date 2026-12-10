import {
  createLocalJWKSet,
  decodeProtectedHeader,
  jwtVerify,
  type JSONWebKeySet,
} from "jose";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ACTIVATION_DELAY_MS, SUCCESSOR_LEAD_MS } from "../signing-key-plan";

// The real Better Auth jwt plugin on an in-memory database, with the
// tokens checked the way the backend checks them: against the published key
// set, for the algorithms it accepts.

// One advisory lock for every "process" (fresh module instance) in a test,
// as Postgres would hold it for every frontend instance.
const lock = vi.hoisted(() => {
  let tail: Promise<void> = Promise.resolve();
  // While true, every acquisition times out.
  const state = { failing: false };
  function acquire(): Promise<() => void> {
    if (state.failing) {
      return Promise.reject(
        new Error("canceling statement due to lock timeout"),
      );
    }
    let release!: () => void;
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    const previous = tail;
    tail = previous.then(() => held);
    return previous.then(() => release);
  }
  return { state, acquire };
});

vi.mock("../auth-db-pool", () => ({
  authDbPool: {
    async connect() {
      let release: (() => void) | null = null;
      return {
        async query(sql: string) {
          if (sql.includes("pg_advisory_xact_lock")) {
            release = await lock.acquire();
          }
          if (sql === "COMMIT" || sql === "ROLLBACK") {
            release?.();
            release = null;
          }
          return { rows: [] };
        },
        release() {},
      };
    },
  },
}));

const captureException = vi.hoisted(() => vi.fn());
vi.mock("@sentry/nextjs", () => ({ captureException }));

const BACKEND_ALGORITHMS = ["RS256", "ES256"];
const HOUR_MS = 60 * 60 * 1000;
const DAY_MS = 24 * HOUR_MS;

type KeyRow = Record<string, unknown>;
let db: { UserAuthJwks: KeyRow[] } & Record<string, unknown[]>;

interface Instance {
  sign: () => Promise<string>;
  publishedKeys: () => Promise<JSONWebKeySet>;
  // Waits out a rotation the last read started after its response.
  settle: () => Promise<unknown>;
}

// A frontend process running this release: its own copy of the module state.
async function startThisRelease(): Promise<Instance> {
  vi.resetModules();
  const { SIGNING_KEY_OPTIONS, settledRotation } = await import(
    "../signing-keys"
  );
  return startInstance(SIGNING_KEY_OPTIONS, settledRotation);
}

// A frontend process still running the release before this one.
async function startPreviousRelease(): Promise<Instance> {
  return startInstance(
    { jwks: { keyPairConfig: { alg: "ES256" } } },
    async () => null,
  );
}

async function startInstance(
  keyOptions: Record<string, unknown>,
  settle: () => Promise<unknown>,
): Promise<Instance> {
  const { betterAuth } = await import("better-auth");
  const { memoryAdapter } = await import("better-auth/adapters/memory");
  const { jwt } = await import("better-auth/plugins");
  const { signJWT } = await import("better-auth/plugins/jwt");
  const auth = betterAuth({
    baseURL: "http://localhost:3000",
    secret: "test-secret-that-is-at-least-32-chars",
    database: memoryAdapter(db),
    plugins: [
      jwt({ schema: { jwks: { modelName: "UserAuthJwks" } }, ...keyOptions }),
    ],
  });
  return {
    async sign() {
      const context = await auth.$context;
      const iat = Math.floor(Date.now() / 1000);
      return signJWT({ context } as never, {
        options: keyOptions,
        payload: { sub: "user-1", aud: "authenticated", iat, exp: iat + 3600 },
      });
    },
    async publishedKeys() {
      return (await auth.api.getJwks()) as JSONWebKeySet;
    },
    settle,
  };
}

async function backendAccepts(token: string, keys: JSONWebKeySet) {
  const { iat } = JSON.parse(
    Buffer.from(token.split(".")[1], "base64url").toString(),
  ) as { iat: number };
  try {
    await jwtVerify(token, createLocalJWKSet(keys), {
      algorithms: BACKEND_ALGORITHMS,
      // Judged at the moment it was issued, so only the key decides.
      currentDate: new Date(iat * 1000),
    });
    return true;
  } catch {
    return false;
  }
}

function algOf(token: string) {
  return decodeProtectedHeader(token).alg;
}

function advance(ms: number) {
  vi.setSystemTime(new Date(Date.now() + ms));
}

function rsaKeys(keys: JSONWebKeySet) {
  return keys.keys.filter((key) => key.kty === "RSA");
}

// A key saved months ago, before the jwks table had an `alg` column (the live
// P-256 key).
async function seedLegacyKey() {
  const previous = await startPreviousRelease();
  const token = await previous.sign();
  for (const row of db.UserAuthJwks) {
    row.alg = null;
    row.crv = null;
  }
  advance(30 * DAY_MS);
  return token;
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date("2026-12-03T12:00:00Z"));
  db = {
    UserAuthJwks: [],
    user: [],
    session: [],
    account: [],
    verification: [],
  };
  captureException.mockReset();
  lock.state.failing = false;
});

afterEach(() => {
  vi.useRealTimers();
});

describe("moving the signing key from P-256 to RSA-3072", () => {
  it("publishes the new key first, then signs with it, then drops the old one a day later", async () => {
    const oldToken = await seedLegacyKey();
    const instance = await startThisRelease();
    await instance.publishedKeys();
    await instance.settle();

    const firstKeys = await instance.publishedKeys();
    expect(db.UserAuthJwks).toContainEqual(
      expect.objectContaining({ alg: "ES256", crv: "P-256" }),
    );
    expect(firstKeys.keys).toHaveLength(2);
    expect(firstKeys.keys).toContainEqual(
      expect.objectContaining({ kty: "EC", crv: "P-256", alg: "ES256" }),
    );
    const [rsa] = rsaKeys(firstKeys);
    expect(rsa.alg).toBe("RS256");
    expect(Buffer.from(rsa.n as string, "base64url").length * 8).toBe(3072);

    // Not yet: the backend may have fetched the key set just before.
    expect(algOf(await instance.sign())).toBe("ES256");

    advance(ACTIVATION_DELAY_MS);
    const newToken = await instance.sign();
    expect(algOf(newToken)).toBe("RS256");
    expect(decodeProtectedHeader(newToken).kid).toBe(rsa.kid);
    expect(await backendAccepts(newToken, await instance.publishedKeys())).toBe(
      true,
    );
    expect(await backendAccepts(oldToken, await instance.publishedKeys())).toBe(
      true,
    );

    advance(DAY_MS - 1000);
    expect(await backendAccepts(oldToken, await instance.publishedKeys())).toBe(
      true,
    );

    advance(1000);
    const lastKeys = await instance.publishedKeys();
    expect(lastKeys.keys.map((key) => key.kty)).toEqual(["RSA"]);
    expect(await backendAccepts(oldToken, lastKeys)).toBe(false);
    expect(await backendAccepts(await instance.sign(), lastKeys)).toBe(true);
    expect(db.UserAuthJwks).toHaveLength(2);
  });

  it("lets a process still on the previous release keep going without making another P-256 key", async () => {
    await seedLegacyKey();
    const previous = await startPreviousRelease();
    const next = await startThisRelease();
    await next.publishedKeys();
    await next.settle();

    expect(algOf(await previous.sign())).toBe("ES256");
    advance(ACTIVATION_DELAY_MS);
    const token = await previous.sign();

    expect(algOf(token)).toBe("RS256");
    expect(await backendAccepts(token, await previous.publishedKeys())).toBe(
      true,
    );
    expect(db.UserAuthJwks).toHaveLength(2);
  });

  it("makes one key when every process of a deploy starts at once", async () => {
    await seedLegacyKey();
    const instances = [
      await startThisRelease(),
      await startThisRelease(),
      await startThisRelease(),
    ];

    await Promise.all(
      instances.flatMap((instance) => [
        instance.sign(),
        instance.publishedKeys(),
        instance.sign(),
      ]),
    );
    await Promise.all(instances.map((instance) => instance.settle()));

    expect(rsaKeys(await instances[0].publishedKeys())).toHaveLength(1);
    expect(db.UserAuthJwks).toHaveLength(2);
  });

  it("doesn't make token requests wait on the lock while a key can sign", async () => {
    await seedLegacyKey();
    const instance = await startThisRelease();
    const releaseLock = await lock.acquire();
    const signing = instance.sign();
    let timer: ReturnType<typeof setTimeout> | undefined;

    try {
      const token = await Promise.race([
        signing,
        new Promise<never>((_, reject) => {
          timer = setTimeout(
            () => reject(new Error("waited on the lock")),
            5000,
          );
        }),
      ]);
      expect(algOf(token)).toBe("ES256");
    } finally {
      clearTimeout(timer);
      releaseLock();
      // Drain the request and its rotation even when the guard won, so
      // neither writes into the next test's database.
      await signing.catch(() => undefined);
      await instance.settle();
    }
    expect(rsaKeys(await instance.publishedKeys())).toHaveLength(1);
  });

  it("signs with RSA-3072 from the first token on a fresh install", async () => {
    const instances = [await startThisRelease(), await startThisRelease()];

    const tokens = await Promise.all(
      instances.map((instance) => instance.sign()),
    );

    expect(tokens.map(algOf)).toEqual(["RS256", "RS256"]);
    const keys = await instances[0].publishedKeys();
    expect(keys.keys).toHaveLength(1);
    for (const token of tokens) {
      expect(await backendAccepts(token, keys)).toBe(true);
    }
  });

  it("keeps signing with the old key when a rotation fails, and tries again a minute later", async () => {
    await seedLegacyKey();
    lock.state.failing = true;
    const instance = await startThisRelease();

    const token = await instance.sign();
    await instance.settle();
    lock.state.failing = false;

    expect(algOf(token)).toBe("ES256");
    expect(await backendAccepts(token, await instance.publishedKeys())).toBe(
      true,
    );
    await instance.settle();
    expect(captureException).toHaveBeenCalledTimes(1);
    expect(rsaKeys(await instance.publishedKeys())).toHaveLength(0);

    advance(60 * 1000);
    await instance.publishedKeys();
    await instance.settle();
    advance(ACTIVATION_DELAY_MS);

    expect(algOf(await instance.sign())).toBe("RS256");
  });

  it("refuses to sign on a fresh install while the lock fails, rather than let each request make a key, and recovers on the next request", async () => {
    lock.state.failing = true;
    const instances = [await startThisRelease(), await startThisRelease()];

    const attempts = await Promise.allSettled(
      instances.flatMap((instance) => [
        instance.sign(),
        instance.sign(),
        instance.publishedKeys(),
      ]),
    );

    for (const attempt of attempts) {
      expect(attempt).toMatchObject({
        status: "rejected",
        reason: { body: { code: "SIGNING_KEY_UNAVAILABLE" } },
      });
    }
    expect(db.UserAuthJwks).toHaveLength(0);

    // No retry delay when nothing can sign: the very next request rotates.
    lock.state.failing = false;
    const tokens = await Promise.all(
      instances.map((instance) => instance.sign()),
    );

    expect(tokens.map(algOf)).toEqual(["RS256", "RS256"]);
    expect(db.UserAuthJwks).toHaveLength(1);
  });

  it("keeps publishing an expired key for its grace period while no key can sign", async () => {
    const instance = await startThisRelease();
    const firstKid = decodeProtectedHeader(await instance.sign()).kid;
    const expiry = Date.now() + 90 * DAY_MS;
    lock.state.failing = true;

    vi.setSystemTime(new Date(expiry - 10 * 60 * 1000));
    const lastToken = await instance.sign();
    await instance.settle();
    vi.setSystemTime(new Date(expiry + 30 * 60 * 1000));

    const keys = await instance.publishedKeys();
    expect(keys.keys.map((key) => key.kid)).toEqual([firstKid]);
    expect(await backendAccepts(lastToken, keys)).toBe(true);
    await expect(instance.sign()).rejects.toMatchObject({
      body: { code: "SIGNING_KEY_UNAVAILABLE" },
    });
    expect(db.UserAuthJwks).toHaveLength(1);

    lock.state.failing = false;
    const token = await instance.sign();
    expect(decodeProtectedHeader(token).kid).not.toBe(firstKid);
    expect(await backendAccepts(token, await instance.publishedKeys())).toBe(
      true,
    );
  });

  it("keeps signing when a late rotation makes the next key just before the old one expires", async () => {
    const instance = await startThisRelease();
    const firstKid = decodeProtectedHeader(await instance.sign()).kid;
    const expiry = Date.now() + 90 * DAY_MS;
    lock.state.failing = true;
    vi.setSystemTime(new Date(expiry - SUCCESSOR_LEAD_MS + 1000));
    await instance.sign();
    await instance.settle();

    lock.state.failing = false;
    vi.setSystemTime(new Date(expiry - 60 * 1000));
    expect(decodeProtectedHeader(await instance.sign()).kid).toBe(firstKid);
    await instance.settle();
    expect(rsaKeys(await instance.publishedKeys())).toHaveLength(2);

    advance(61 * 1000);
    const token = await instance.sign();
    expect(decodeProtectedHeader(token).kid).not.toBe(firstKid);
    expect(await backendAccepts(token, await instance.publishedKeys())).toBe(
      true,
    );
  });

  it("replaces the key ahead of its 90-day expiry the same way", async () => {
    const instance = await startThisRelease();
    const firstToken = await instance.sign();
    const firstKid = decodeProtectedHeader(firstToken).kid;
    const expiry = Date.now() + 90 * DAY_MS;

    vi.setSystemTime(new Date(expiry - SUCCESSOR_LEAD_MS - 1000));
    expect(decodeProtectedHeader(await instance.sign()).kid).toBe(firstKid);
    expect(rsaKeys(await instance.publishedKeys())).toHaveLength(1);

    advance(2000);
    expect(decodeProtectedHeader(await instance.sign()).kid).toBe(firstKid);
    await instance.settle();
    expect(rsaKeys(await instance.publishedKeys())).toHaveLength(2);

    advance(ACTIVATION_DELAY_MS);
    const nextToken = await instance.sign();
    expect(decodeProtectedHeader(nextToken).kid).not.toBe(firstKid);

    vi.setSystemTime(new Date(expiry + DAY_MS - 1000));
    expect(
      (await instance.publishedKeys()).keys.map((key) => key.kid),
    ).toContain(firstKid);
    advance(1000);
    expect(
      (await instance.publishedKeys()).keys.map((key) => key.kid),
    ).not.toContain(firstKid);
    expect(
      await backendAccepts(nextToken, await instance.publishedKeys()),
    ).toBe(true);
  });
});
