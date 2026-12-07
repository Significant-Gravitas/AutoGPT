/**
 * Post-cutover sweep of Supabase GoTrue users into the Better Auth tables.
 *
 * The BULK copy is done by backend Prisma migration
 * 20260716120000_copy_supabase_users_to_better_auth, which runs in the
 * normal `prisma migrate deploy` pipeline step. This script is the same
 * copy as a re-runnable sweep: run it once AFTER the frontend has switched
 * to Better Auth, to catch users who signed up (or changed identities) via
 * GoTrue between the migration running and the flip. Trigger it via the
 * "Supabase Auth Sweep" GitHub workflow, or by hand.
 *
 * Copies:
 *   - auth.users        -> platform."UserAuthIdentity"
 *   - email/password    -> platform."UserAuthAccount" (providerId = 'credential';
 *                          bcrypt hashes carry over because Better Auth is
 *                          configured to verify with bcrypt)
 *   - auth.identities   -> platform."UserAuthAccount" (google / github / discord)
 *
 * Keep SUPABASE_JWT_SECRET set in the frontend environment for the duration
 * of the bridge window so pre-migration sessions keep working.
 *
 * Usage:
 *   DATABASE_URL=postgresql://... \
 *   SUPABASE_AUTH_CUTOVER_AT='<actual-cutover-timestamp-with-zone>' \
 *     npx tsx scripts/migrate-supabase-auth.ts
 *
 * SUPABASE_AUTH_CUTOVER_AT is when the frontend switched to Better Auth, as
 * an ISO timestamp with a zone. GoTrue changes after it are not trusted, so
 * passwords are only copied from GoTrue rows last changed at or before it,
 * and a password reset in GoTrue before the cutover also reaches Better Auth.
 * Confirmed late password changes require a Better Auth reset. Ambiguous
 * cases stay in place for operator review. A missing or invalid cutover
 * timestamp skips password reconciliation. Identity and OAuth copy still runs.
 * Password reconciliation assumes the bulk migration ran in a UTC Postgres
 * session, since its credential timestamps are stored without a time zone.
 *
 * Idempotent: every insert is guarded (ON CONFLICT DO NOTHING / NOT EXISTS)
 * and a synced password matches GoTrue on the next run, so the script is
 * safe to re-run. Each batch of users runs in its own transaction; the
 * script exits non-zero on the first failed batch.
 */
import { Pool } from "pg";
import {
  parseCutoverAt,
  syncChangedPasswords,
} from "./migrate-supabase-auth.helpers";

const BATCH_SIZE = 1000;

async function tableExists(pool: Pool, qualifiedName: string) {
  const { rows } = await pool.query<{ reg: string | null }>(
    "SELECT to_regclass($1)::text AS reg",
    [qualifiedName],
  );
  return rows[0]?.reg != null;
}

async function columnExists(
  pool: Pool,
  schema: string,
  table: string,
  column: string,
) {
  const { rows } = await pool.query(
    `SELECT 1 FROM information_schema.columns
     WHERE table_schema = $1 AND table_name = $2 AND column_name = $3`,
    [schema, table, column],
  );
  return rows.length > 0;
}

async function main() {
  if (!process.env.DATABASE_URL) {
    console.error("DATABASE_URL is not set");
    process.exit(1);
  }

  const cutover = parseCutoverAt(process.env.SUPABASE_AUTH_CUTOVER_AT);
  if (cutover) {
    console.log(
      `syncing GoTrue password resets made before ${cutover.toISOString()}`,
    );
  } else {
    console.warn(
      "SUPABASE_AUTH_CUTOVER_AT is unset, not an ISO timestamp with a zone, " +
        "or in the future: skipping password copy and sync. New GoTrue " +
        "passwords and GoTrue password resets will NOT reach Better Auth.",
    );
  }

  const pool = new Pool({ connectionString: process.env.DATABASE_URL });

  try {
    if (!(await tableExists(pool, "auth.users"))) {
      console.log("auth.users does not exist — nothing to migrate");
      return;
    }

    const hasIdentities = await tableExists(pool, "auth.identities");
    const hasAuditLog =
      cutover !== null && (await tableExists(pool, "auth.audit_log_entries"));
    // GoTrue added identities.provider_id (the provider's user id) in newer
    // versions; older schemas only carry it inside identity_data->>'sub'.
    const providerAccountIdExpr =
      hasIdentities &&
      (await columnExists(pool, "auth", "identities", "provider_id"))
        ? "COALESCE(i.provider_id::text, i.identity_data->>'sub', i.user_id::text)"
        : "COALESCE(i.identity_data->>'sub', i.user_id::text)";

    const { rows: totals } = await pool.query<{ n: string }>(
      "SELECT count(*)::text AS n FROM auth.users",
    );
    console.log(`auth.users rows: ${totals[0].n}`);

    let lastId = "00000000-0000-0000-0000-000000000000";
    let processed = 0;
    let usersInserted = 0;
    let credentialAccounts = 0;
    let oauthAccounts = 0;
    let credentialsSynced = 0;
    let credentialsRemoved = 0;
    let credentialsNeedingReview = 0;
    let keptBetterAuthCredentials = 0;
    let sessionsRevoked = 0;

    for (;;) {
      const { rows: batch } = await pool.query<{ id: string }>(
        "SELECT id::text FROM auth.users WHERE id > $1::uuid ORDER BY id LIMIT $2",
        [lastId, BATCH_SIZE],
      );
      if (batch.length === 0) break;

      const ids = batch.map((r) => r.id);
      lastId = ids[ids.length - 1];

      const client = await pool.connect();
      try {
        await client.query("BEGIN");
        await client.query("SET LOCAL TIME ZONE 'UTC'");

        // 1) auth.users -> platform."UserAuthIdentity". Skip deleted users and rows
        //    without an email. The NOT EXISTS email guard skips users whose
        //    email is already taken by a different Better Auth user instead
        //    of failing the whole batch on the unique(email) index.
        const userRes = await client.query(
          `INSERT INTO platform."UserAuthIdentity"
             (id, name, email, "emailVerified", role, banned, "preferredName",
              "createdAt", "updatedAt")
           SELECT
             u.id::text,
             COALESCE(
               u.raw_user_meta_data->>'name',
               u.raw_user_meta_data->>'full_name',
               split_part(u.email, '@', 1)
             ),
             u.email,
             (u.email_confirmed_at IS NOT NULL),
             CASE
               WHEN COALESCE(u.is_super_admin, false) OR u.role = 'admin'
               THEN 'admin' ELSE 'user'
             END,
             (u.banned_until IS NOT NULL AND u.banned_until > now()),
             u.raw_user_meta_data->>'preferred_name',
             COALESCE(u.created_at, now()),
             COALESCE(u.updated_at, now())
           FROM auth.users u
           WHERE u.id = ANY($1::uuid[])
             AND u.email IS NOT NULL
             AND u.deleted_at IS NULL
             AND NOT EXISTS (
               SELECT 1 FROM platform."UserAuthIdentity" pu
               WHERE pu.email = u.email AND pu.id <> u.id::text
             )
           ON CONFLICT (id) DO NOTHING`,
          [ids],
        );

        // 2) Email/password credentials -> platform."UserAuthAccount", only
        //    from GoTrue rows last changed at or before the cutover. This
        //    also keeps a credential deleted in 2b from coming back.
        let credRes = { rowCount: 0 as number | null };
        if (cutover) {
          credRes = await client.query(
            `INSERT INTO platform."UserAuthAccount"
             (id, "accountId", "providerId", "userId", password, "createdAt", "updatedAt")
           SELECT
             gen_random_uuid()::text,
             u.id::text,
             'credential',
             u.id::text,
             u.encrypted_password,
             COALESCE(u.created_at, now()) AT TIME ZONE 'UTC',
             u.updated_at AT TIME ZONE 'UTC'
           FROM auth.users u
           WHERE u.id = ANY($1::uuid[])
             AND u.encrypted_password IS NOT NULL
             AND length(u.encrypted_password) > 0
             AND EXISTS (
               SELECT 1 FROM platform."UserAuthIdentity" pu WHERE pu.id = u.id::text
             )
             AND u.updated_at <= $2::timestamptz
             AND NOT EXISTS (
               SELECT 1 FROM platform."UserAuthAccount" a
               WHERE a."userId" = u.id::text AND a."providerId" = 'credential'
             )`,
            [ids, cutover.toISOString()],
          );
        }

        // 2b) Credentials copied earlier whose GoTrue password has changed.
        const syncRes = cutover
          ? await syncChangedPasswords(client, ids, cutover, hasAuditLog)
          : {
              credentialsSynced: 0,
              credentialsRemoved: 0,
              credentialsNeedingReview: 0,
              keptBetterAuthCredentials: 0,
              sessionsRevoked: 0,
            };
        // 3) OAuth identities -> platform."UserAuthAccount". provider 'email' is the
        //    GoTrue-internal credential identity and is skipped (handled
        //    above); only providers Better Auth is configured for migrate.
        let oauthRes = { rowCount: 0 as number | null };
        if (hasIdentities) {
          oauthRes = await client.query(
            `INSERT INTO platform."UserAuthAccount"
               (id, "accountId", "providerId", "userId", "createdAt", "updatedAt")
             SELECT
               gen_random_uuid()::text,
               ${providerAccountIdExpr},
               i.provider,
               i.user_id::text,
               COALESCE(i.created_at, now()),
               COALESCE(i.updated_at, now())
             FROM auth.identities i
             WHERE i.user_id = ANY($1::uuid[])
               AND i.provider IN ('google', 'github', 'discord')
               AND EXISTS (
                 SELECT 1 FROM platform."UserAuthIdentity" pu WHERE pu.id = i.user_id::text
               )
               AND NOT EXISTS (
                 SELECT 1 FROM platform."UserAuthAccount" a
                 WHERE a."userId" = i.user_id::text AND a."providerId" = i.provider
               )`,
            [ids],
          );
        }

        await client.query("COMMIT");

        processed += ids.length;
        usersInserted += userRes.rowCount ?? 0;
        credentialAccounts += credRes.rowCount ?? 0;
        oauthAccounts += oauthRes.rowCount ?? 0;
        credentialsSynced += syncRes.credentialsSynced;
        credentialsRemoved += syncRes.credentialsRemoved;
        credentialsNeedingReview += syncRes.credentialsNeedingReview;
        keptBetterAuthCredentials += syncRes.keptBetterAuthCredentials;
        sessionsRevoked += syncRes.sessionsRevoked;
        console.log(
          `processed ${processed} users ` +
            `(+${userRes.rowCount ?? 0} users, ` +
            `+${credRes.rowCount ?? 0} credential accounts, ` +
            `+${oauthRes.rowCount ?? 0} oauth accounts, ` +
            `${syncRes.credentialsSynced} passwords synced from GoTrue, ` +
            `${syncRes.credentialsRemoved} credentials removed, ` +
            `${syncRes.keptBetterAuthCredentials} kept as changed in Better Auth, ` +
            `${syncRes.sessionsRevoked} sessions revoked)`,
        );
      } catch (error) {
        await client.query("ROLLBACK").catch(() => {});
        throw error;
      } finally {
        client.release();
      }
    }

    console.log(
      `done: ${processed} auth.users processed, ` +
        `${usersInserted} users migrated, ` +
        `${credentialAccounts} credential accounts, ` +
        `${oauthAccounts} oauth accounts, ` +
        `${credentialsSynced} passwords synced from GoTrue, ` +
        `${credentialsRemoved} credentials removed for a password reset, ` +
        `${sessionsRevoked} sessions revoked, ` +
        `${keptBetterAuthCredentials} passwords kept as changed in Better Auth`,
    );
    if (credentialsNeedingReview > 0) {
      console.warn(
        `${credentialsNeedingReview} credentials need review. Check the GoTrue auth audit logs privately before resetting them in Better Auth.`,
      );
      process.exitCode = 1;
    }
  } finally {
    await pool.end();
  }
}

main().catch((error) => {
  console.error("migration failed:", error);
  process.exit(1);
});
