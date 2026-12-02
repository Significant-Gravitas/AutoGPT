interface ChangedCredentialRow {
  id: string;
  userId: string;
  goTruePassword: string;
  writtenAfterCutover: boolean;
  goTrueChangedAfterCutover: boolean;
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
  if (!raw || !ISO_WITH_ZONE.test(raw.trim())) return null;
  const cutover = new Date(raw.trim());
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
 *   - Otherwise GoTrue changed after the cutover, which cannot be told apart
 *     from someone with the old password touching the GoTrue row. Neither
 *     hash is trusted: the credential is deleted, so the user must reset
 *     their password (their OAuth accounts stay).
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
) {
  const { rows } = await client.query(
    `SELECT a.id, a."userId", u.encrypted_password AS "goTruePassword",
       COALESCE((a."updatedAt" AT TIME ZONE 'UTC') >= $2::timestamptz, true)
         AS "writtenAfterCutover",
       COALESCE(u.updated_at > $2::timestamptz, true)
         AS "goTrueChangedAfterCutover"
     FROM platform."UserAuthAccount" a
     JOIN auth.users u ON a."userId" = u.id::text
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
  const toSync = open.filter((row) => !row.goTrueChangedAfterCutover);
  const toRemove = open.filter((row) => row.goTrueChangedAfterCutover);
  const keptBetterAuthPasswords = rows.length - open.length;

  let passwordsSynced = 0;
  if (toSync.length > 0) {
    const synced = await client.query(
      `UPDATE platform."UserAuthAccount" a
       SET password = s.password, "updatedAt" = now() AT TIME ZONE 'UTC'
       FROM unnest($1::text[], $2::text[]) AS s(id, password)
       WHERE a.id = s.id`,
      [toSync.map((row) => row.id), toSync.map((row) => row.goTruePassword)],
    );
    passwordsSynced = synced.rowCount ?? 0;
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
  if (open.length > 0) {
    const revoked = await client.query(
      `DELETE FROM platform."UserAuthSession" WHERE "userId" = ANY($1::text[])`,
      [open.map((row) => row.userId)],
    );
    sessionsRevoked = revoked.rowCount ?? 0;
  }

  return {
    passwordsSynced,
    credentialsRemoved,
    removedCredentialUserIDs: toRemove.map((row) => row.userId),
    keptBetterAuthPasswords,
    sessionsRevoked,
  };
}
