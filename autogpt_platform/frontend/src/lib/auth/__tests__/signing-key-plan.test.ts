import type { Jwk } from "better-auth/plugins/jwt";
import { describe, expect, it } from "vitest";
import {
  ACTIVATION_DELAY_MS,
  forBetterAuth,
  isLive,
  retirements,
  withAlgorithm,
} from "../signing-key-plan";

const T0 = new Date("2026-12-03T12:00:00Z");

function at(ms: number) {
  return new Date(T0.getTime() + ms);
}

function key(id: string, fields: Partial<Jwk> = {}): Jwk {
  return {
    id,
    publicKey: JSON.stringify({ kty: "RSA", n: "x", e: "AQAB" }),
    privateKey: "{}",
    createdAt: T0,
    alg: "RS256",
    ...fields,
  };
}

function signers(keys: Jwk[], now: Date) {
  return forBetterAuth(keys, now)
    .filter((k) => isLive(k, now))
    .map((k) => k.id);
}

describe("withAlgorithm", () => {
  it.each([
    [
      { kty: "EC", crv: "P-256" },
      { alg: "ES256", crv: "P-256" },
    ],
    [
      { kty: "EC", crv: "P-521" },
      { alg: "ES512", crv: "P-521" },
    ],
    [
      { kty: "OKP", crv: "Ed25519" },
      { alg: "EdDSA", crv: "Ed25519" },
    ],
    [{ kty: "RSA" }, { alg: "RS256" }],
  ])(
    "reads a stored key without an alg from its own JWK (%j)",
    (jwk, found) => {
      const legacy = key("k", {
        publicKey: JSON.stringify(jwk),
        alg: undefined,
      });

      expect(withAlgorithm(legacy)).toMatchObject(found);
    },
  );

  it("leaves a key it can't read alone", () => {
    const legacy = key("k", { publicKey: "not json", alg: undefined });

    expect(withAlgorithm(legacy)).toBe(legacy);
  });
});

describe("activation", () => {
  it("never leaves two keys made in the same millisecond both waiting", () => {
    const keys = [key("a"), key("b")];

    expect(signers(keys, T0)).toEqual(["a", "b"]);
  });

  it("lets a waiting key sign at once when the key before it expires first", () => {
    const previous = key("previous", {
      createdAt: at(-90 * 24 * 60 * 60 * 1000),
      expiresAt: at(60_000),
    });
    const next = key("next");

    expect(signers([previous, next], at(30_000))).toEqual(["previous"]);
    expect(signers([previous, next], at(61_000))).toEqual(["next"]);
  });

  it("starts a key at once when no older key could still sign", () => {
    const expired = key("old", { expiresAt: at(-1) });
    const fresh = key("new", { createdAt: at(1000) });

    expect(signers([expired, fresh], at(1000))).toEqual(["new"]);
  });
});

describe("retirements", () => {
  it("moves an earlier attempt's stamp to when the new key starts, leaving no gap", () => {
    const legacy = key("legacy", {
      alg: "ES256",
      createdAt: at(-1000),
      expiresAt: at(60_000),
    });
    const current = key("current", { createdAt: at(30_000) });

    expect(retirements([legacy, current], at(31_000))).toEqual([
      { key: legacy, expiresAt: at(30_000 + ACTIVATION_DELAY_MS) },
    ]);
  });

  it("retires at once an old-algorithm key that is still live after the switch", () => {
    const current = key("current");
    const stray = key("stray", { alg: "ES256", createdAt: at(1) });
    const now = at(ACTIVATION_DELAY_MS * 2);

    expect(retirements([current, stray], now)).toEqual([
      { key: stray, expiresAt: now },
    ]);
  });
});
