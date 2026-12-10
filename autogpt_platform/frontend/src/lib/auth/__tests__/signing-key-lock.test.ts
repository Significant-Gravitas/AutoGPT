import { beforeEach, describe, expect, it, vi } from "vitest";

const client = vi.hoisted(() => ({
  queries: [] as string[],
  released: 0,
  failOn: null as string | null,
}));

vi.mock("../auth-db-pool", () => ({
  authDbPool: {
    async connect() {
      return {
        async query(sql: string) {
          client.queries.push(sql.split(" ").slice(0, 2).join(" "));
          if (client.failOn && sql.includes(client.failOn)) {
            throw new Error("canceling statement due to lock timeout");
          }
          return { rows: [] };
        },
        release() {
          client.released += 1;
        },
      };
    },
  },
}));

import { withSigningKeyLock } from "../signing-key-lock";

beforeEach(() => {
  client.queries = [];
  client.released = 0;
  client.failOn = null;
});

describe("withSigningKeyLock", () => {
  it("runs the work inside the advisory lock's transaction, then commits", async () => {
    const result = await withSigningKeyLock(async () => {
      client.queries.push("work");
      return "done";
    });

    expect(result).toBe("done");
    expect(client.queries).toEqual([
      "BEGIN",
      "SET LOCAL",
      "SELECT pg_advisory_xact_lock(hashtextextended($1,",
      "work",
      "COMMIT",
    ]);
    expect(client.released).toBe(1);
  });

  it("rolls back, releases the connection and rethrows when the work fails", async () => {
    const failure = new Error("insert failed");

    await expect(
      withSigningKeyLock(async () => {
        throw failure;
      }),
    ).rejects.toBe(failure);

    expect(client.queries.at(-1)).toBe("ROLLBACK");
    expect(client.queries).not.toContain("COMMIT");
    expect(client.released).toBe(1);
  });

  it("never runs the work when the lock times out", async () => {
    client.failOn = "pg_advisory_xact_lock";
    const work = vi.fn();

    await expect(withSigningKeyLock(work)).rejects.toThrow("lock timeout");

    expect(work).not.toHaveBeenCalled();
    expect(client.queries.at(-1)).toBe("ROLLBACK");
    expect(client.released).toBe(1);
  });
});
