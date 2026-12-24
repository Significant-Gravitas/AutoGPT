import { createHash } from "node:crypto";
import { describe, expect, it, vi } from "vitest";
import {
  PREVIEW_ACCOUNTS,
  type QueryExecutor,
  assertSafeSchemaName,
  closePool,
  deterministicUserID,
  seedRoster,
} from "../seed-preview-accounts.helpers";

describe("preview account roster", () => {
  it("seeds the five standard accounts on the previews subdomain", () => {
    expect(PREVIEW_ACCOUNTS).toHaveLength(5);
    for (const account of PREVIEW_ACCOUNTS) {
      expect(account.email.endsWith("@previews.agpt.co")).toBe(true);
    }
  });

  it("uses addresses the login page's @agpt.co SSO block does not match", () => {
    // useLoginPage.ts gates on email.includes("@agpt.co"); the roster relies
    // on the subdomain not containing that substring.
    for (const account of PREVIEW_ACCOUNTS) {
      expect(account.email.includes("@agpt.co")).toBe(false);
    }
  });

  it("grants admin only to preview-admin", () => {
    const admins = PREVIEW_ACCOUNTS.filter((a) => a.role === "admin");
    expect(admins.map((a) => a.email)).toEqual([
      "preview-admin@previews.agpt.co",
    ]);
  });
});

describe("deterministicUserID", () => {
  it("matches an independently computed sha256 truncation and the pinned literal", () => {
    const email = "preview-admin@previews.agpt.co";
    const hex = createHash("sha256").update(email).digest("hex").slice(0, 32);
    const independent = [
      hex.slice(0, 8),
      hex.slice(8, 12),
      hex.slice(12, 16),
      hex.slice(16, 20),
      hex.slice(20, 32),
    ].join("-");
    expect(deterministicUserID(email)).toBe(independent);
    // Pinned literal so an accidental derivation change (which would orphan
    // IDs the seeder previously inserted) fails loudly.
    expect(deterministicUserID(email)).toBe(
      "5702fe7e-71d4-12ed-0728-436c56f6e8d1",
    );
  });

  it("derives distinct, stable, uuid-shaped IDs across the whole roster", () => {
    const userIDs = PREVIEW_ACCOUNTS.map((a) => deterministicUserID(a.email));
    expect(new Set(userIDs).size).toBe(PREVIEW_ACCOUNTS.length);
    for (const [i, account] of PREVIEW_ACCOUNTS.entries()) {
      expect(userIDs[i]).toBe(deterministicUserID(account.email));
      expect(userIDs[i]).toMatch(
        /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/,
      );
    }
  });
});

describe("assertSafeSchemaName", () => {
  it("accepts plain lowercase identifiers", () => {
    expect(assertSafeSchemaName("platform")).toBe("platform");
    expect(assertSafeSchemaName("my_schema2")).toBe("my_schema2");
  });

  it("rejects anything that could break out of an identifier position", () => {
    for (const bad of ['platform"; DROP TABLE x; --', "Platform", "1abc", ""]) {
      expect(() => assertSafeSchemaName(bad)).toThrow(/Unsafe schema name/);
    }
  });
});

describe("closePool", () => {
  it("preserves the seed result when pool shutdown fails", async () => {
    const reportError = vi.fn();

    await expect(
      closePool(
        {
          async end() {
            throw new Error("shutdown failed");
          },
        },
        reportError,
      ),
    ).resolves.toBeUndefined();
    expect(reportError).toHaveBeenCalledWith(
      "Preview account seeder cleanup failed: shutdown failed",
    );
  });
});

const SEED_HASH = "$2a$10$seedhashseedhashseedhashseedha";
const FOREIGN_HASH = "$2a$10$foreignhashforeignhashforeignh";

const OPTIONS = {
  identityTable: '"platform"."UserAuthIdentity"',
  accountTable: '"platform"."UserAuthAccount"',
  passwordHash: SEED_HASH,
  // A fresh bcrypt hash of the preview password differs on every run, so
  // stand in for bcrypt's compare: only the seed hash "verifies".
  passwordMatches: async (storedHash: string) => storedHash === SEED_HASH,
};

interface Identity {
  id: string;
  email: string;
  role: string;
  emailVerified: boolean;
}

interface AccountRow {
  id: string;
  userId: string;
  providerId: string;
  accountId: string;
  password: string | null;
}

/**
 * In-memory stand-in for the Better Auth tables that understands exactly the
 * statements seedRoster issues, so tests can assert the end state.
 */
function fakeDatabase(initial: {
  identities?: Identity[];
  accounts?: AccountRow[];
}) {
  const identities = (initial.identities ?? []).map((i) => ({ ...i }));
  const accounts = [...(initial.accounts ?? [])];
  let nextID = 0;

  const client: QueryExecutor = {
    async query(text: string, params: unknown[] = []) {
      const onIdentity = text.includes("UserAuthIdentity");
      const onAccount = text.includes("UserAuthAccount");

      if (onIdentity && text.startsWith("INSERT")) {
        const [id, , email, role] = params as string[];
        if (identities.some((i) => i.id === id || i.email === email)) {
          return { rows: [], rowCount: 0 };
        }
        identities.push({ id, email, role, emailVerified: true });
        return { rows: [], rowCount: 1 };
      }
      if (onIdentity && text.startsWith("SELECT")) {
        const match = identities.find((i) => i.email === params[0]);
        return { rows: match ? [{ id: match.id }] : [], rowCount: 0 };
      }
      if (onIdentity && text.startsWith("UPDATE")) {
        const [id, role] = params as string[];
        const match = identities.find((i) => i.id === id);
        if (match) Object.assign(match, { role, emailVerified: true });
        return { rows: [], rowCount: match ? 1 : 0 };
      }
      if (onAccount && text.startsWith("SELECT")) {
        const rows = accounts.filter((a) => a.userId === params[0]);
        return { rows, rowCount: rows.length };
      }
      if (onAccount && text.startsWith("INSERT")) {
        const [userID, password] = params as string[];
        accounts.push({
          id: `account-${nextID++}`,
          userId: userID,
          providerId: "credential",
          accountId: userID,
          password,
        });
        return { rows: [], rowCount: 1 };
      }
      throw new Error(`Unscripted statement: ${text.slice(0, 60)}`);
    },
  };

  return {
    client,
    identity: (email: string) => identities.find((i) => i.email === email),
    accountsOf: (userID: string) => accounts.filter((a) => a.userId === userID),
  };
}

function seededRoster() {
  const identities = PREVIEW_ACCOUNTS.map((a) => ({
    id: deterministicUserID(a.email),
    email: a.email,
    role: a.role,
    emailVerified: true,
  }));
  const accounts = identities.map(({ id }) => ({
    id: `seed-${id}`,
    userId: id,
    providerId: "credential",
    accountId: id,
    password: SEED_HASH,
  }));
  return { identities, accounts };
}

const ADMIN_EMAIL = "preview-admin@previews.agpt.co";
const STRANGER_ID = "registered-by-someone-else";

function strangerIdentity() {
  return {
    id: STRANGER_ID,
    email: ADMIN_EMAIL,
    role: "user",
    emailVerified: false,
  };
}

function credential(userID: string, password: string): AccountRow {
  return {
    id: `credential-${userID}`,
    userId: userID,
    providerId: "credential",
    accountId: userID,
    password,
  };
}

describe("seedRoster", () => {
  it("creates all five identities and credentials on a fresh database", async () => {
    const db = fakeDatabase({});
    const result = await seedRoster(db.client, OPTIONS);
    expect(result).toEqual({
      createdIdentities: 5,
      createdAccounts: 5,
      refused: [],
    });
    for (const account of PREVIEW_ACCOUNTS) {
      expect(
        db
          .accountsOf(deterministicUserID(account.email))
          .map((a) => a.password),
      ).toEqual([SEED_HASH]);
    }
  });

  it("is idempotent: a re-run over earlier seeds creates and refuses nothing", async () => {
    const { identities, accounts } = seededRoster();
    const db = fakeDatabase({ identities, accounts });

    const result = await seedRoster(db.client, OPTIONS);

    expect(result).toEqual({
      createdIdentities: 0,
      createdAccounts: 0,
      refused: [],
    });
    for (const { id } of identities) {
      expect(db.accountsOf(id)).toEqual([
        expect.objectContaining({ id: `seed-${id}`, password: SEED_HASH }),
      ]);
    }
  });

  it("refuses an identity someone registered with their own password and leaves its role alone", async () => {
    const db = fakeDatabase({
      identities: [strangerIdentity()],
      accounts: [credential(STRANGER_ID, FOREIGN_HASH)],
    });

    const result = await seedRoster(db.client, OPTIONS);

    expect(result.refused).toEqual([
      {
        email: ADMIN_EMAIL,
        reason: "its password is not PREVIEW_ACCOUNTS_PASSWORD",
      },
    ]);
    expect(db.identity(ADMIN_EMAIL)).toMatchObject({
      role: "user",
      emailVerified: false,
    });
    expect(db.accountsOf(STRANGER_ID).map((a) => a.password)).toEqual([
      FOREIGN_HASH,
    ]);
    // The rest of the roster still seeds.
    expect(result.createdIdentities).toBe(4);
  });

  it("refuses an identity with an OAuth account next to the preview password", async () => {
    const db = fakeDatabase({
      identities: [strangerIdentity()],
      accounts: [
        credential(STRANGER_ID, SEED_HASH),
        {
          id: "google",
          userId: STRANGER_ID,
          providerId: "google",
          accountId: "google-sub-123",
          password: null,
        },
      ],
    });

    const result = await seedRoster(db.client, OPTIONS);

    expect(result.refused).toEqual([
      expect.objectContaining({ email: ADMIN_EMAIL }),
    ]);
    expect(result.refused[0].reason).toContain("google");
    expect(db.identity(ADMIN_EMAIL)?.role).toBe("user");
  });

  it("refuses an identity whose only sign-in method is OAuth", async () => {
    const db = fakeDatabase({
      identities: [strangerIdentity()],
      accounts: [
        {
          id: "github",
          userId: STRANGER_ID,
          providerId: "github",
          accountId: "gh-1",
          password: null,
        },
      ],
    });

    const result = await seedRoster(db.client, OPTIONS);

    expect(result.refused[0]?.reason).toContain("github");
    expect(db.identity(ADMIN_EMAIL)?.role).toBe("user");
  });

  it("refuses an identity with no sign-in method", async () => {
    const db = fakeDatabase({ identities: [strangerIdentity()] });

    const result = await seedRoster(db.client, OPTIONS);

    expect(result.refused[0]?.reason).toBe("it has no sign-in method");
    expect(db.accountsOf(STRANGER_ID)).toHaveLength(0);
  });

  it("treats a hash the verifier cannot read as foreign", async () => {
    const db = fakeDatabase({
      identities: [strangerIdentity()],
      accounts: [credential(STRANGER_ID, "not-a-bcrypt-hash")],
    });

    const result = await seedRoster(db.client, {
      ...OPTIONS,
      passwordMatches: async (storedHash) => {
        if (!storedHash.startsWith("$2")) throw new Error("Invalid hash");
        return storedHash === SEED_HASH;
      },
    });

    expect(result.refused).toHaveLength(1);
  });

  it("converges role and emailVerified on an earlier seed under a legacy id", async () => {
    const legacyID = "6d08c936-9f91-dadf-0744-a7c3789b322c"; // old md5-derived ID
    const db = fakeDatabase({
      identities: [
        {
          id: legacyID,
          email: ADMIN_EMAIL,
          role: "user",
          emailVerified: false,
        },
      ],
      accounts: [credential(legacyID, SEED_HASH)],
    });

    const result = await seedRoster(db.client, OPTIONS);

    expect(result.refused).toEqual([]);
    expect(db.identity(ADMIN_EMAIL)).toMatchObject({
      id: legacyID,
      role: "admin",
      emailVerified: true,
    });
    expect(db.accountsOf(legacyID).map((a) => a.password)).toEqual([SEED_HASH]);
  });

  it("refuses to attach a credential when the deterministic id is taken by a different user", async () => {
    // Identity insert no-ops (id occupied) AND the roster email resolves to
    // nothing — attaching the shared password to the occupying user would be
    // a credential grant to a stranger.
    const db = fakeDatabase({
      identities: [
        {
          id: deterministicUserID(ADMIN_EMAIL),
          email: "someone@else.com",
          role: "user",
          emailVerified: true,
        },
      ],
    });

    await expect(seedRoster(db.client, OPTIONS)).rejects.toThrow(
      /neither existed nor could be created/,
    );
  });
});
