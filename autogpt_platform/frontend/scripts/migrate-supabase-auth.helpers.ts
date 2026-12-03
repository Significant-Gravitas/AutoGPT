interface ChangedCredentialRow {
  id: string;
  userId: string;
  goTruePassword: string;
  writtenAfterCutover: boolean;
  goTrueRowUpdatedAfterCutover: boolean;
  hasLatePasswordChange: boolean;
}

/** The subset of a pg client the sweep needs — injectable for tests. */
export interface SweepClient {
  query(
    text: string,
    params?: unknown[],
  ): Promise<{ rows: ChangedCredentialRow[]; rowCount: number | null }>;
}

const ISO_WITH_ZONE =
  /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})$/;

/**
 * Reads the cutover time: when the frontend switched to Better Auth. Only
 * an ISO timestamp with an explicit zone in the past is accepted; anything
 * else returns null and the sweep leaves passwords alone.
 */
export function parseCutoverAt(raw: string | undefined, now = new Date()) {
  const timestamp = raw?.trim();
  if (!timestamp || !ISO_WITH_ZONE.test(timestamp)) return null;
  const date = timestamp.slice(0, 10);
  const calendarDay = new Date(date + "T00:00:00Z");
  if (
    Number.isNaN(calendarDay.getTime()) ||
    !calendarDay.toISOString().startsWith(date)
  ) {
    return null;
  }
  const cutover = new Date(timestamp);
  if (Number.isNaN(cutover.getTime()) || cutover > now) return null;
  return cutover;
}

/**
 * Brings copied credentials up to date with a password reset done in GoTrue
 * before the cutover, so the old (possibly leaked) password stops working.
 * Looks only at credentials whose hash differs from GoTrue's:
 *
 *   - Better Auth wrote it after the cutover: the user changed it there, so
 *     it is kept.
 *   - Otherwise, GoTrue's row last changed at or before the cutover: GoTrue's
 *     hash is the user's latest trusted password and is copied over.
 *   - A GoTrue audit event records a password change after cutover: remove
 *     the migrated credential and require a reset in Better Auth.
 *   - A newer GoTrue user row without that evidence needs operator review.
 *     Sign-ins and profile updates can also change the row timestamp.
 *
 * Users whose credential is synced or deleted lose their Better Auth
 * sessions. Comparisons are in UTC. Both rows are locked for the caller's
 * batch transaction and the update writes the exact hash this read, so
 * neither side can change in between. A synced credential matches GoTrue
 * on the next run, so re-runs do nothing.
 */
export async function syncChangedPasswords(
  client: SweepClient,
  userIDs: string[],
  cutover: Date,
  hasAuditLog: boolean,
) {
  const latePasswordChanges = hasAuditLog
    ? `SELECT DISTINCT payload->>'actor_id' AS user_id
       FROM auth.audit_log_entries
       WHERE payload->>'action' = 'user_updated_password'
         AND payload->>'actor_id' = ANY(($1::uuid[])::text[])
         AND created_at > $2::timestamptz`
    : "SELECT NULL::text AS user_id WHERE false";
  const { rows } = await client.query(
    `SELECT a.id, a."userId", u.encrypted_password AS "goTruePassword",
       COALESCE((a."updatedAt" AT TIME ZONE 'UTC') >= $2::timestamptz, true)
         AS "writtenAfterCutover",
       COALESCE(u.updated_at > $2::timestamptz, true)
         AS "goTrueRowUpdatedAfterCutover",
       (late.user_id IS NOT NULL) AS "hasLatePasswordChange"
     FROM platform."UserAuthAccount" a
     JOIN auth.users u ON a."userId" = u.id::text
     LEFT JOIN (${latePasswordChanges}) late ON late.user_id = u.id::text
     WHERE u.id = ANY($1::uuid[])
       AND a."providerId" = 'credential'
       AND a."accountId" = a."userId"
       AND u.encrypted_password IS NOT NULL
       AND length(u.encrypted_password) > 0
       AND a.password IS DISTINCT FROM u.encrypted_password
     FOR UPDATE OF a, u`,
    [userIDs, cutover.toISOString()],
  );

  const open = rows.filter((row) => !row.writtenAfterCutover);
  const toSync = open.filter(
    (row) => !row.goTrueRowUpdatedAfterCutover && !row.hasLatePasswordChange,
  );
  const toRemove = open.filter((row) => row.hasLatePasswordChange);
  const credentialsNeedingReview =
    open.length - toSync.length - toRemove.length;
  const keptBetterAuthCredentials = rows.length - open.length;

  let credentialsSynced = 0;
  if (toSync.length > 0) {
    const synced = await client.query(
      `UPDATE platform."UserAuthAccount" a
       SET password = s.password
       FROM unnest($1::text[], $2::text[]) AS s(id, password)
       WHERE a.id = s.id`,
      [toSync.map((row) => row.id), toSync.map((row) => row.goTruePassword)],
    );
    credentialsSynced = synced.rowCount ?? 0;
  }

  let credentialsRemoved = 0;
  if (toRemove.length > 0) {
    const removed = await client.query(
      `DELETE FROM platform."UserAuthAccount" WHERE id = ANY($1::text[])`,
      [toRemove.map((row) => row.id)],
    );
    credentialsRemoved = removed.rowCount ?? 0;
  }

  let sessionsRevoked = 0;
  const affectedUsers = [...toSync, ...toRemove].map((row) => row.userId);
  if (affectedUsers.length > 0) {
    const revoked = await client.query(
      `DELETE FROM platform."UserAuthSession" WHERE "userId" = ANY($1::text[])`,
      [affectedUsers],
    );
    sessionsRevoked = revoked.rowCount ?? 0;
  }

  return {
    credentialsSynced,
    credentialsRemoved,
    credentialsNeedingReview,
    keptBetterAuthCredentials,
    sessionsRevoked,
  };
}
