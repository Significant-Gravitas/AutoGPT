import { createHash } from "node:crypto";

/**
 * The login accounts every preview environment is seeded with. The
 * "@previews.agpt.co" subdomain dodges the frontend's "@agpt.co" SSO-only
 * login block, and `role` is what the backend's admin gate reads (Better
 * Auth mints it into the JWT role claim).
 */
export const PREVIEW_ACCOUNTS = [
  {
    email: "preview-admin@previews.agpt.co",
    name: "preview-admin",
    role: "admin",
  },
  {
    email: "preview-existing@previews.agpt.co",
    name: "preview-existing",
    role: "user",
  },
  {
    email: "preview-clean@previews.agpt.co",
    name: "preview-clean",
    role: "user",
  },
  { email: "preview-pro@previews.agpt.co", name: "preview-pro", role: "user" },
  {
    email: "preview-enterprise@previews.agpt.co",
    name: "preview-enterprise",
    role: "user",
  },
] as const;

/**
 * Deterministic user id for FRESH inserts: uuid-shaped truncation of
 * SHA-256(email). These are stable login handles only; product entitlements
 * are outside this auth seeder. Legacy branch databases may carry identities
 * whose IDs were derived with Postgres md5(email)::uuid. Re-seeding remains
 * safe because identities are matched by email before any ID is derived, so
 * the derivation only has to be stable, not backward-identical.
 */
export function deterministicUserID(email: string): string {
  // SHA-256 provides a stable mapping from public roster emails to IDs; this
  // is not a security digest, so secrecy and password-hashing properties are
  // irrelevant here.
  const hex = createHash("sha256").update(email).digest("hex").slice(0, 32);
  return [
    hex.slice(0, 8),
    hex.slice(8, 12),
    hex.slice(12, 16),
    hex.slice(16, 20),
    hex.slice(20, 32),
  ].join("-");
}

/**
 * Schema names come from the AUTH_DB_SCHEMA env var and are interpolated as
 * SQL identifiers, so refuse anything that isn't a plain lowercase
 * identifier rather than attempting to escape it.
 */
export function assertSafeSchemaName(schema: string): string {
  if (!/^[a-z_][a-z0-9_]*$/.test(schema)) {
    throw new Error(`Unsafe schema name: ${JSON.stringify(schema)}`);
  }
  return schema;
}

interface PoolCloser {
  end(): Promise<void>;
}

/** Closes the pool without allowing cleanup to replace the seed outcome. */
export async function closePool(
  pool: PoolCloser,
  reportError: (message: string) => void = console.error,
) {
  try {
    await pool.end();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    reportError(`Preview account seeder cleanup failed: ${message}`);
  }
}

interface QueryResultLike {
  rows: {
    id?: string;
    providerId?: string;
    accountId?: string;
    password?: string | null;
  }[];
  rowCount: number | null;
}

/** The subset of a pg client the seeder needs — injectable for tests. */
export interface QueryExecutor {
  query(text: string, params?: unknown[]): Promise<QueryResultLike>;
}

interface SeedRosterOptions {
  identityTable: string;
  accountTable: string;
  passwordHash: string;
  /** Whether a stored hash verifies against the configured preview password. */
  passwordMatches(storedHash: string): Promise<boolean>;
}

async function hashMatches(
  passwordMatches: SeedRosterOptions["passwordMatches"],
  storedHash: string | null | undefined,
) {
  if (!storedHash) return false;
  try {
    return await passwordMatches(storedHash);
  } catch {
    return false;
  }
}

/**
 * Roster addresses are public, so anyone may have signed up with one before
 * the first seed, and whatever they created under that identity (API keys,
 * integrations) would come with it. An identity that already exists is only
 * trusted as an earlier seed when its one sign-in method is a credential
 * that verifies against the preview password. Returns why it is not
 * trusted, or null when it is.
 */
async function reasonNotASeed(
  client: QueryExecutor,
  userID: string,
  opts: SeedRosterOptions,
) {
  const { rows } = await client.query(
    `SELECT id, "providerId", "accountId", password FROM ${opts.accountTable}
     WHERE "userId" = $1`,
    [userID],
  );
  if (rows.length === 0) return "it has no sign-in method";
  if (rows.length > 1) {
    const providers = rows.map((row) => row.providerId).join(", ");
    return `it has ${rows.length} sign-in methods (${providers})`;
  }
  const [only] = rows;
  if (only.providerId !== "credential" || only.accountId !== userID) {
    return `its sign-in method is ${only.providerId}, not the preview password`;
  }
  if (!(await hashMatches(opts.passwordMatches, only.password))) {
    return "its password is not PREVIEW_ACCOUNTS_PASSWORD";
  }
  return null;
}

/**
 * Seeds the roster into the given (already-open, ideally transactional)
 * client. Extracted from the CLI entry so the orchestration — idempotency,
 * email-match attachment, id-collision refusal, refusal of identities that
 * are not earlier seeds, role convergence — is unit testable without a
 * database.
 */
export async function seedRoster(
  client: QueryExecutor,
  opts: SeedRosterOptions,
) {
  const { identityTable, accountTable, passwordHash } = opts;
  let createdIdentities = 0;
  let createdAccounts = 0;
  const refused: { email: string; reason: string }[] = [];

  for (const account of PREVIEW_ACCOUNTS) {
    // Bare ON CONFLICT DO NOTHING arbitrates on ANY constraint, so both
    // "id already taken" and "email already registered" (including a
    // concurrent seeder racing this one) no-op instead of aborting the
    // transaction.
    const insertedIdentity = await client.query(
      `INSERT INTO ${identityTable}
         (id, name, email, "emailVerified", role, "createdAt", "updatedAt")
       VALUES ($1, $2, $3, true, $4, now(), now())
       ON CONFLICT DO NOTHING`,
      [
        deterministicUserID(account.email),
        account.name,
        account.email,
        account.role,
      ],
    );
    createdIdentities += insertedIdentity.rowCount ?? 0;

    // Resolve the id by email AFTER the insert: this is the identity the
    // credential must attach to whether the row pre-existed (possibly under
    // a legacy id), was just created, or was created by a concurrent run. If
    // it's still absent, the deterministic id belongs to some other user and
    // the insert no-opped — attaching a credential to that id would hand the
    // preview password to an unrelated account, so fail loudly instead.
    const identity = await client.query(
      `SELECT id FROM ${identityTable} WHERE email = $1`,
      [account.email],
    );
    const userID = identity.rows[0]?.id;
    if (!userID) {
      throw new Error(
        `Identity for ${account.email} neither existed nor could be ` +
          "created (its deterministic id is taken by a different user)",
      );
    }

    if (insertedIdentity.rowCount === 1) {
      await client.query(
        `INSERT INTO ${accountTable}
           (id, "accountId", "providerId", "userId", password, "createdAt", "updatedAt")
         VALUES (gen_random_uuid()::text, $1, 'credential', $1, $2, now(), now())`,
        [userID, passwordHash],
      );
      createdAccounts += 1;
      continue;
    }

    const reason = await reasonNotASeed(client, userID, opts);
    if (reason) {
      refused.push({ email: account.email, reason });
      continue;
    }

    // The roster is the source of truth: converge an earlier seed even if a
    // long-lived preview has drifted. One from an older seed generation, or
    // a DB cloned from a template, may carry the wrong role or an unverified
    // email, and preview-admin's role='admin' is the property the roster
    // exists to guarantee.
    await client.query(
      `UPDATE ${identityTable}
       SET role = $2, "emailVerified" = true, "updatedAt" = now()
       WHERE id = $1
         AND (role IS DISTINCT FROM $2 OR "emailVerified" IS DISTINCT FROM true)`,
      [userID, account.role],
    );
  }

  return { createdIdentities, createdAccounts, refused };
}
