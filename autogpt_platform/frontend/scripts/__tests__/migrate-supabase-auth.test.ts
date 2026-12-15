import { describe, expect, it } from "vitest";
import {
  type SweepClient,
  parseCutoverAt,
  syncChangedPasswords,
} from "../migrate-supabase-auth.helpers";

interface Credential {
  id: string;
  userId: string;
  password: string;
  updatedAt: number;
}

interface GoTrueUser {
  id: string;
  encryptedPassword: string;
  updatedAt: number;
  passwordChangedAt?: number;
}

/**
 * In-memory stand-in for auth.users and the Better Auth tables that answers
 * the statements syncChangedPasswords issues with the same rules as their
 * SQL, so tests can assert the end state. `afterSelect` runs once the
 * candidate rows are read, to simulate a write racing the sweep.
 */
function fakeDatabase(initial: {
  users: GoTrueUser[];
  credentials: Credential[];
  afterSelect?: (users: GoTrueUser[]) => void;
}) {
  const users = initial.users.map((u) => ({ ...u }));
  let credentials = [...initial.credentials];
  let sessions = initial.users.map((u) => ({ userId: u.id }));

  const client: SweepClient = {
    async query(text: string, params: unknown[] = []) {
      const ids = params[0] as string[];
      if (text.startsWith("SELECT")) {
        const cutover = Date.parse(params[1] as string);
        const rows = credentials.flatMap((credential) => {
          const user = users.find((u) => u.id === credential.userId);
          if (!user || !ids.includes(user.id)) return [];
          if (!user.encryptedPassword) return [];
          if (credential.password === user.encryptedPassword) return [];
          return [
            {
              id: credential.id,
              userId: credential.userId,
              goTruePassword: user.encryptedPassword,
              writtenAfterCutover: credential.updatedAt > cutover,
              goTrueRowUpdatedAfterCutover: user.updatedAt > cutover,
              hasLatePasswordChange:
                text.includes("auth.audit_log_entries") &&
                (user.passwordChangedAt ?? 0) > cutover,
            },
          ];
        });
        initial.afterSelect?.(users);
        return { rows, rowCount: rows.length };
      }
      if (text.startsWith("UPDATE")) {
        const passwords = params[1] as string[];
        let rowCount = 0;
        credentials = credentials.map((credential) => {
          const index = ids.indexOf(credential.id);
          if (index === -1) return credential;
          rowCount += 1;
          return {
            ...credential,
            password: passwords[index],
            updatedAt: text.includes('"updatedAt"')
              ? Date.now()
              : credential.updatedAt,
          };
        });
        return { rows: [], rowCount };
      }
      if (text.startsWith("DELETE") && text.includes("UserAuthAccount")) {
        const before = credentials.length;
        credentials = credentials.filter((c) => !ids.includes(c.id));
        return { rows: [], rowCount: before - credentials.length };
      }
      if (text.startsWith("DELETE") && text.includes("UserAuthSession")) {
        const before = sessions.length;
        sessions = sessions.filter((s) => !ids.includes(s.userId));
        return { rows: [], rowCount: before - sessions.length };
      }
      throw new Error(`Unscripted statement: ${text.slice(0, 60)}`);
    },
  };

  return {
    client,
    users,
    passwordOf: (userID: string) =>
      credentials.find((c) => c.userId === userID)?.password,
    sessionsOf: (userID: string) => sessions.filter((s) => s.userId === userID),
  };
}

const COPIED_AT = Date.parse("2026-07-16T12:00:00Z");
const BEFORE_CUTOVER = Date.parse("2026-07-18T12:00:00Z");
const CUTOVER = new Date("2026-07-20T09:00:00Z");
const AFTER_CUTOVER = Date.parse("2026-07-25T12:00:00Z");
const LATER_STILL = Date.parse("2026-08-01T12:00:00Z");

const USERS: GoTrueUser[] = [
  // Reset in GoTrue before the cutover; Better Auth still has the copy.
  {
    id: "reset-before-cutover",
    encryptedPassword: "new",
    updatedAt: BEFORE_CUTOVER,
  },
  // Changed in Better Auth after the cutover, then GoTrue's row moved even
  // later (a sign-in or metadata update).
  { id: "changed-in-ba", encryptedPassword: "gotrue", updatedAt: LATER_STILL },
  // Hashes differ and GoTrue's row changed after the cutover: ambiguous.
  {
    id: "gotrue-after-cutover",
    encryptedPassword: "late",
    updatedAt: AFTER_CUTOVER,
    passwordChangedAt: AFTER_CUTOVER,
  },
];

const CREDENTIALS: Credential[] = [
  {
    id: "c1",
    userId: "reset-before-cutover",
    password: "old",
    updatedAt: COPIED_AT,
  },
  {
    id: "c2",
    userId: "changed-in-ba",
    password: "better-auth",
    updatedAt: AFTER_CUTOVER,
  },
  {
    id: "c3",
    userId: "gotrue-after-cutover",
    password: "copied",
    updatedAt: COPIED_AT,
  },
];

function scenario(afterSelect?: (users: GoTrueUser[]) => void) {
  return fakeDatabase({ users: USERS, credentials: CREDENTIALS, afterSelect });
}

const ALL = USERS.map((u) => u.id);

describe("syncChangedPasswords", () => {
  it("copies a GoTrue reset made before the cutover and revokes that user's sessions", async () => {
    const db = scenario();

    const result = await syncChangedPasswords(db.client, ALL, CUTOVER, true);

    expect(db.passwordOf("reset-before-cutover")).toBe("new");
    expect(db.sessionsOf("reset-before-cutover")).toHaveLength(0);
    expect(result).toEqual({
      credentialsSynced: 1,
      credentialsRemoved: 1,
      credentialsNeedingReview: 0,
      keptBetterAuthCredentials: 1,
      sessionsRevoked: 2,
    });
  });

  it("keeps a password Better Auth wrote after the cutover, even when GoTrue's row is newer", async () => {
    const db = scenario();

    await syncChangedPasswords(db.client, ALL, CUTOVER, true);

    expect(db.passwordOf("changed-in-ba")).toBe("better-auth");
    expect(db.sessionsOf("changed-in-ba")).toHaveLength(1);
  });

  it("deletes the credential and signs the user out when GoTrue changed after the cutover", async () => {
    const db = scenario();

    await syncChangedPasswords(db.client, ALL, CUTOVER, true);

    expect(db.passwordOf("gotrue-after-cutover")).toBeUndefined();
    expect(db.sessionsOf("gotrue-after-cutover")).toHaveLength(0);
  });

  it("still reconciles a credential copied exactly at the cutover", async () => {
    const db = fakeDatabase({
      users: USERS,
      credentials: CREDENTIALS.map((credential) =>
        credential.userId === "gotrue-after-cutover"
          ? { ...credential, updatedAt: CUTOVER.getTime() }
          : credential,
      ),
    });

    const result = await syncChangedPasswords(db.client, ALL, CUTOVER, true);

    expect(result.credentialsRemoved).toBe(1);
    expect(db.passwordOf("gotrue-after-cutover")).toBeUndefined();
    expect(db.sessionsOf("gotrue-after-cutover")).toHaveLength(0);
  });

  it("leaves an ambiguous credential and session intact without a password audit event", async () => {
    const db = scenario();
    const result = await syncChangedPasswords(db.client, ALL, CUTOVER, false);

    expect(result.credentialsNeedingReview).toBe(1);
    expect(db.passwordOf("gotrue-after-cutover")).toBe("copied");
    expect(db.sessionsOf("gotrue-after-cutover")).toHaveLength(1);
  });

  it("still recognizes a migrated credential when GoTrue changes the password after a sweep", async () => {
    const db = scenario();
    await syncChangedPasswords(db.client, ALL, CUTOVER, true);

    const user = db.users.find((u) => u.id === "reset-before-cutover")!;
    user.encryptedPassword = "changed-after-sweep";
    user.updatedAt = LATER_STILL;
    user.passwordChangedAt = LATER_STILL;

    const result = await syncChangedPasswords(db.client, ALL, CUTOVER, true);
    expect(result.credentialsRemoved).toBe(1);
    expect(db.passwordOf(user.id)).toBeUndefined();
  });

  it("writes the hash it read, not one changed after the read", async () => {
    const db = scenario((users) => {
      const user = users.find((u) => u.id === "reset-before-cutover");
      if (user) user.encryptedPassword = "changed-mid-sweep";
    });

    await syncChangedPasswords(db.client, ALL, CUTOVER, true);

    expect(db.passwordOf("reset-before-cutover")).toBe("new");
  });

  it("is idempotent: a second run changes nothing", async () => {
    const db = scenario();
    await syncChangedPasswords(db.client, ALL, CUTOVER, true);

    const second = await syncChangedPasswords(db.client, ALL, CUTOVER, true);

    expect(second).toMatchObject({
      credentialsSynced: 0,
      credentialsRemoved: 0,
      sessionsRevoked: 0,
    });
  });
});

describe("parseCutoverAt", () => {
  const NOW = new Date("2026-12-02T00:00:00Z");

  it("accepts an ISO timestamp with an explicit zone", () => {
    expect(parseCutoverAt("2026-07-20T09:00:00Z", NOW)).toEqual(CUTOVER);
    expect(parseCutoverAt("2026-07-20T11:00:00+02:00", NOW)).toEqual(CUTOVER);
  });

  it("turns password sync off when the cutover is missing, zoneless, unparsable or in the future", () => {
    for (const raw of [
      undefined,
      "",
      "2026-07-20T09:00:00",
      "2026-07-20",
      "yesterday",
      "2026-13-45T99:00:00Z",
      "2026-02-30T09:00:00Z",
      "2026-04-31T09:00:00+04:00",
      "2027-01-01T00:00:00Z",
    ]) {
      expect(parseCutoverAt(raw, NOW)).toBeNull();
    }
  });
});
