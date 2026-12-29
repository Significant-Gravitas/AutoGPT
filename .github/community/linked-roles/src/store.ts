import { DAY, type Env } from "./env";
import type { ExtraRole, Tier } from "./tier";

export interface LinkRow {
  discord_id: string;
  github_id: number;
  github_login: string;
  opened_prs: number;
  merged_prs: number;
  applied_role_id: string | null;
  // JSON: a list of ExtraEntry.
  extra_state: string;
  dirty_since: number | null;
  // 1 when a merge set dirty_since, so only a higher merged count clears it.
  dirty_merge: number;
  apply_due_at: number | null;
  // When the bot first found the member not in the server or at the rules screen.
  waiting_since: number | null;
  linked_at: number;
  synced_at: number;
}

export type Entry = "link" | "linked_role";

export type JoinOutcome = "joined" | "already_member" | "banned" | "guild_limit" | "error" | "not_attempted";

// "dirty": a webhook saw a new PR. "due": the role needs setting. "stale": not
// recounted for a day.
export type BatchKind = "dirty" | "due" | "stale";

export interface BatchItem {
  kind: BatchKind;
  row: LinkRow;
}

export async function getTiers(env: Env): Promise<Tier[]> {
  const { results } = await env.DB.prepare("SELECT role_id, name, min_opened, min_merged FROM tiers").all<Tier>();
  return results;
}

export async function getExtraRoles(env: Env): Promise<ExtraRole[]> {
  const { results } = await env.DB.prepare(
    "SELECT role_id, name, min_opened, min_merged FROM extra_roles",
  ).all<ExtraRole>();
  return results;
}

// One extra role this member has earned. "bot": the bot gave it. "hand": the
// member already had it when they earned it. `at` is when this was recorded,
// and `off` means a person has since taken the role off.
export interface ExtraEntry {
  role_id: string;
  by: "bot" | "hand";
  at: number;
  off: boolean;
}

// A row that can't be read counts as empty. The bot then treats every extra
// role the member holds as given by hand, and never removes it.
export function parseExtraState(text: string | null | undefined): ExtraEntry[] {
  try {
    const parsed: unknown = JSON.parse(text ?? "[]");
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (entry): entry is ExtraEntry =>
        typeof entry === "object" &&
        entry !== null &&
        typeof entry.role_id === "string" &&
        (entry.by === "bot" || entry.by === "hand") &&
        typeof entry.at === "number" &&
        typeof entry.off === "boolean",
    );
  } catch {
    return [];
  }
}

export function getLinkByDiscord(env: Env, discordId: string): Promise<LinkRow | null> {
  return env.DB.prepare("SELECT * FROM links WHERE discord_id = ?").bind(discordId).first<LinkRow>();
}

export function getLinkByGitHub(env: Env, githubId: number): Promise<LinkRow | null> {
  return env.DB.prepare("SELECT * FROM links WHERE github_id = ?").bind(githubId).first<LinkRow>();
}

export interface NewLink {
  discordId: string;
  githubId: number;
  githubLogin: string;
  opened: number;
  merged: number;
  now: number;
  // True when the PRs couldn't be counted, so the cron counts them first.
  dirty: boolean;
  // On a relink to a different GitHub account, the roles the member holds now,
  // or null if they couldn't be read.
  heldRoles?: readonly string[] | null;
  // The link's extra-role record as read before `heldRoles`. The roles filter
  // applies only if the record is still this, so a grant recorded after the
  // roles were read keeps its entry.
  expectedState?: string | null;
}

// One GitHub account per Discord account, and the link follows GitHub: any
// other Discord account's link to this GitHub account is deleted, and a link
// this Discord account had to another GitHub account is replaced. Counts only
// go down when the GitHub account changes. `applied_role_id` is kept so the
// next apply can take off a role the old link earned.
export async function saveLink(env: Env, link: NewLink): Promise<LinkRow> {
  const [, upserted] = await env.DB.batch<LinkRow>([
    env.DB.prepare("DELETE FROM links WHERE github_id = ?1 AND discord_id != ?2").bind(link.githubId, link.discordId),
    env.DB.prepare(
      `INSERT INTO links (discord_id, github_id, github_login, opened_prs, merged_prs,
                          applied_role_id, dirty_since, apply_due_at, linked_at, synced_at)
       VALUES (?1, ?2, ?3, ?4, ?5, NULL, CASE WHEN ?7 THEN ?6 ELSE NULL END, ?6, ?6, ?6)
       ON CONFLICT (discord_id) DO UPDATE SET
         opened_prs = CASE WHEN links.github_id = excluded.github_id
                           THEN MAX(links.opened_prs, excluded.opened_prs) ELSE excluded.opened_prs END,
         merged_prs = CASE WHEN links.github_id = excluded.github_id
                           THEN MAX(links.merged_prs, excluded.merged_prs) ELSE excluded.merged_prs END,
         -- A different GitHub account starts a new link, so removals by a person
         -- under the old one are forgotten. Who gave each role is kept, so the
         -- next apply can take off what the bot gave and the new account doesn't earn.
         -- Only roles the member still holds keep an entry, so a removal the cron
         -- hasn't seen yet is forgotten too. That filter is skipped if the record
         -- changed after the roles were read, since a grant recorded since then
         -- isn't in them.
         extra_state = CASE WHEN links.github_id = excluded.github_id THEN links.extra_state
                            ELSE (SELECT json_group_array(json(entry.value)) FROM json_each(links.extra_state) AS entry
                                  WHERE json_extract(entry.value, '$.off') = 0
                                    AND (?8 IS NULL OR links.extra_state IS NOT ?9
                                         OR json_extract(entry.value, '$.role_id') IN (SELECT value FROM json_each(?8)))) END,
         github_id = excluded.github_id,
         github_login = excluded.github_login,
         dirty_since = excluded.dirty_since,
         dirty_merge = 0,
         apply_due_at = excluded.apply_due_at,
         waiting_since = NULL,
         linked_at = excluded.linked_at,
         synced_at = excluded.synced_at
       RETURNING *`,
    ).bind(
      link.discordId,
      link.githubId,
      link.githubLogin,
      link.opened,
      link.merged,
      link.now,
      link.dirty ? 1 : 0,
      link.heldRoles ? JSON.stringify(link.heldRoles) : null,
      link.expectedState ?? null,
    ),
  ]);
  const row = upserted.results[0];
  if (!row) throw new Error("saving the link returned no row");
  return row;
}

export async function deleteLink(env: Env, discordId: string): Promise<void> {
  await env.DB.prepare("DELETE FROM links WHERE discord_id = ?").bind(discordId).run();
}

// Returns whether a linked member was marked. An unlinked author writes nothing.
// A merge also sets dirty_merge, so the mark waits for the merged count.
export async function markDirty(env: Env, githubId: number, now: number, merge: boolean): Promise<boolean> {
  const result = await env.DB.prepare(
    "UPDATE links SET dirty_since = COALESCE(dirty_since, ?), dirty_merge = MAX(dirty_merge, ?) WHERE github_id = ?",
  )
    .bind(now, merge ? 1 : 0, githubId)
    .run();
  return result.meta.changes > 0;
}

export interface CountUpdate {
  login: string;
  opened: number;
  merged: number;
  syncedAt: number;
  clearDirty: boolean;
  // `dirty_merge` as the recount read it, and whether the merged count rose.
  // A merge mark that arrives during the recount is kept unless the merged
  // count rose.
  observedMerge: number;
  mergedRose: boolean;
}

// The cron's writes name the GitHub account it read the row for. If the member
// linked a different GitHub account meanwhile, the write matches nothing: the
// new link has its own counts, and its own apply is already due.

// MAX here too: a recount that read the row before a relink to the same GitHub
// account saved higher counts must not lower them. Returns the counts now
// stored, which the roles are set from, or null if nothing was saved.
export async function saveCounts(
  env: Env,
  discordId: string,
  githubId: number,
  update: CountUpdate,
): Promise<{ opened: number; merged: number; dirtySince: number | null; dirtyMerge: number } | null> {
  const stored = await env.DB.prepare(
    `UPDATE links SET github_login = ?1, opened_prs = MAX(opened_prs, ?2), merged_prs = MAX(merged_prs, ?3),
       synced_at = ?4,
       dirty_since = CASE WHEN ?5 AND (dirty_merge = ?8 OR ?9) THEN NULL ELSE dirty_since END,
       dirty_merge = CASE WHEN ?5 AND (dirty_merge = ?8 OR ?9) THEN 0 ELSE dirty_merge END
     WHERE discord_id = ?6 AND github_id = ?7
     RETURNING opened_prs, merged_prs, dirty_since, dirty_merge`,
  )
    .bind(
      update.login,
      update.opened,
      update.merged,
      update.syncedAt,
      update.clearDirty ? 1 : 0,
      discordId,
      githubId,
      update.observedMerge,
      update.mergedRose ? 1 : 0,
    )
    .first<{ opened_prs: number; merged_prs: number; dirty_since: number | null; dirty_merge: number }>();
  return stored === null
    ? null
    : { opened: stored.opened_prs, merged: stored.merged_prs, dirtySince: stored.dirty_since, dirtyMerge: stored.dirty_merge };
}

// After a failed recount the member goes to the back of the queue, so a
// recount that keeps failing can't take a batch slot every run.
// A lapsed mark is dropped, but not a merge mark that arrived after the
// recount read `observedMerge`.
export async function deferRecount(
  env: Env,
  discordId: string,
  githubId: number,
  now: number,
  clearDirty: boolean,
  observedMerge: number,
): Promise<void> {
  await env.DB.prepare(
    `UPDATE links SET synced_at = ?1,
       dirty_since = CASE WHEN ?2 AND dirty_merge = ?5 THEN NULL ELSE dirty_since END,
       dirty_merge = CASE WHEN ?2 AND dirty_merge = ?5 THEN 0 ELSE dirty_merge END
     WHERE discord_id = ?3 AND github_id = ?4`,
  )
    .bind(now, clearDirty ? 1 : 0, discordId, githubId, observedMerge)
    .run();
}

// Saves only if the extra-role record is still `expectedState`, the one the
// apply started from or last wrote itself, so an apply that finishes late
// can't overwrite a grant another apply recorded meanwhile. It clears the due
// time and the waiting only if the link is still the one the apply read, so a
// newer check's schedule stands. Returns whether it saved.
export async function markApplied(
  env: Env,
  discordId: string,
  githubId: number,
  linkedAt: number,
  roleId: string | null,
  extraState: string,
  expectedState: string,
): Promise<boolean> {
  const result = await env.DB.prepare(
    `UPDATE links SET applied_role_id = ?, extra_state = ?,
       apply_due_at = CASE WHEN linked_at = ? THEN NULL ELSE apply_due_at END,
       waiting_since = CASE WHEN linked_at = ? THEN NULL ELSE waiting_since END
     WHERE discord_id = ? AND github_id = ? AND extra_state = ?`,
  )
    .bind(roleId, extraState, linkedAt, linkedAt, discordId, githubId, expectedState)
    .run();
  return result.meta.changes > 0;
}

// Records an extra role the bot just gave, as soon as Discord accepts it, so a
// failure later in the same apply can't lose who gave it. It goes on the
// Discord account's row whatever GitHub account that row now holds, since a
// relink keeps who gave each role. It replaces any entry for the same role,
// and returns the record from just before and just after the write, read in
// one transaction, or null if there's no row.
export async function recordGivenExtra(
  env: Env,
  discordId: string,
  entry: ExtraEntry,
): Promise<{ before: string; after: string } | null> {
  const [before, after] = await env.DB.batch<{ extra_state: string }>([
    env.DB.prepare("SELECT extra_state FROM links WHERE discord_id = ?").bind(discordId),
    env.DB.prepare(
      `UPDATE links SET extra_state = (
         SELECT json_group_array(json(kept.value)) FROM (
           SELECT entry.value AS value FROM json_each(CASE WHEN json_valid(links.extra_state) THEN links.extra_state ELSE '[]' END) AS entry
            WHERE json_extract(entry.value, '$.role_id') IS NOT ?2
           UNION ALL SELECT ?3
         ) AS kept)
       WHERE discord_id = ?1
       RETURNING extra_state`,
    ).bind(discordId, entry.role_id, JSON.stringify(entry)),
  ]);
  const was = before?.results[0]?.extra_state;
  const now = after?.results[0]?.extra_state;
  return was === undefined || now === undefined ? null : { before: was, after: now };
}

// Drops the entries for these roles, so the next apply treats each as not yet
// given and gives it again, as the bot's, if it's still earned.
export async function dropExtraEntries(
  env: Env,
  discordId: string,
  githubId: number,
  roleIds: readonly string[],
): Promise<void> {
  await env.DB.prepare(
    `UPDATE links SET extra_state = (
       SELECT json_group_array(json(entry.value))
         FROM json_each(CASE WHEN json_valid(links.extra_state) THEN links.extra_state ELSE '[]' END) AS entry
        WHERE json_extract(entry.value, '$.role_id') NOT IN (SELECT value FROM json_each(?3)))
     WHERE discord_id = ?1 AND github_id = ?2`,
  )
    .bind(discordId, githubId, JSON.stringify(roleIds))
    .run();
}

export async function isLinked(env: Env, githubId: number): Promise<boolean> {
  return (await env.DB.prepare("SELECT 1 AS found FROM links WHERE github_id = ?").bind(githubId).first()) !== null;
}

export async function scheduleApply(env: Env, discordId: string, githubId: number, dueAt: number): Promise<void> {
  await env.DB.prepare("UPDATE links SET apply_due_at = ? WHERE discord_id = ? AND github_id = ?")
    .bind(dueAt, discordId, githubId)
    .run();
}

// For a member who isn't in the server, or hasn't accepted the rules: the check
// is due again at `dueAt`, and `now` is recorded as when the waiting started
// unless an earlier time already is. It writes only to the link the check read,
// so a check that finishes after the member signed in again writes nothing.
export async function scheduleWait(
  env: Env,
  discordId: string,
  githubId: number,
  linkedAt: number,
  dueAt: number,
  now: number,
): Promise<void> {
  await env.DB.prepare(
    `UPDATE links SET apply_due_at = ?, waiting_since = COALESCE(waiting_since, ?)
     WHERE discord_id = ? AND github_id = ? AND linked_at = ?`,
  )
    .bind(dueAt, now, discordId, githubId, linkedAt)
    .run();
}

// Up to `size` rows: members with new PRs first (least recently synced
// first), then roles that are due, then members not recounted for a day. One
// slot is kept for a due role, so a busy day of new PRs can't hold every role
// change back. Without a GitHub token nothing can be recounted, so only due
// roles are taken, including those of members with new PRs.
export async function selectBatch(
  env: Env,
  now: number,
  size: number,
  options: { recount: boolean },
): Promise<BatchItem[]> {
  const items: BatchItem[] = [];
  const take = (kind: BatchKind, rows: LinkRow[], limit = size) => {
    for (const row of rows) {
      if (items.length >= limit) return;
      if (!items.some((item) => item.row.discord_id === row.discord_id)) items.push({ kind, row });
    }
  };

  if (!options.recount) {
    const due = await env.DB.prepare("SELECT * FROM links WHERE apply_due_at <= ? ORDER BY apply_due_at LIMIT ?")
      .bind(now, size)
      .all<LinkRow>();
    take("due", due.results);
    return items;
  }

  const [dirty, due] = await env.DB.batch<LinkRow>([
    env.DB.prepare("SELECT * FROM links WHERE dirty_since IS NOT NULL ORDER BY synced_at LIMIT ?").bind(size),
    env.DB.prepare(
      "SELECT * FROM links WHERE dirty_since IS NULL AND apply_due_at <= ? ORDER BY apply_due_at LIMIT ?",
    ).bind(now, size),
  ]);
  const keepSlotForDue = size > 1 && (due?.results.length ?? 0) > 0;
  take("dirty", dirty?.results ?? [], keepSlotForDue ? size - 1 : size);
  take("due", due?.results ?? []);
  if (items.length >= size) return items;

  const stale = await env.DB.prepare(
    `SELECT * FROM links
     WHERE dirty_since IS NULL AND (apply_due_at IS NULL OR apply_due_at > ?) AND synced_at < ?
       AND waiting_since IS NULL
     ORDER BY synced_at LIMIT ?`,
  )
    .bind(now, now - DAY, size - items.length)
    .all<LinkRow>();
  take("stale", stale.results);
  return items;
}

export async function recordJoin(env: Env, at: number, entry: Entry, outcome: JoinOutcome): Promise<void> {
  await env.DB.prepare("INSERT INTO join_events (at, entry, outcome) VALUES (?, ?, ?)").bind(at, entry, outcome).run();
}

export interface StoredAppToken {
  value_enc: string;
  expires_at: number;
}

export function getAppToken(env: Env, name: string): Promise<StoredAppToken | null> {
  return env.DB.prepare("SELECT value_enc, expires_at FROM app_tokens WHERE name = ?").bind(name).first<StoredAppToken>();
}

export async function putAppToken(env: Env, name: string, valueEnc: string, expiresAt: number): Promise<void> {
  await env.DB.prepare(
    `INSERT INTO app_tokens (name, value_enc, expires_at) VALUES (?, ?, ?)
     ON CONFLICT (name) DO UPDATE SET value_enc = excluded.value_enc, expires_at = excluded.expires_at`,
  )
    .bind(name, valueEnc, expiresAt)
    .run();
}

export interface Stats {
  linked_members: number;
  members_by_role: { role_id: string | null; name: string | null; members: number }[];
  extra_roles_given: { role_id: string; name: string | null; given: number }[];
  joins_by_day: { day: string; entry: Entry; outcome: JoinOutcome; count: number }[];
}

export async function readStats(env: Env, since: number): Promise<Stats> {
  const [linked, byRole, extras, joins] = await env.DB.batch([
    env.DB.prepare("SELECT COUNT(*) AS n FROM links"),
    env.DB.prepare(
      `SELECT links.applied_role_id AS role_id, tiers.name AS name, COUNT(*) AS members
       FROM links LEFT JOIN tiers ON tiers.role_id = links.applied_role_id
       GROUP BY links.applied_role_id ORDER BY members DESC`,
    ),
    // Copies of each extra role the bot gave and nobody has taken off.
    env.DB.prepare(
      `SELECT json_extract(entry.value, '$.role_id') AS role_id, extra_roles.name AS name, COUNT(*) AS given
       FROM links, json_each(links.extra_state) AS entry
       LEFT JOIN extra_roles ON extra_roles.role_id = json_extract(entry.value, '$.role_id')
       WHERE json_extract(entry.value, '$.by') = 'bot' AND json_extract(entry.value, '$.off') = 0
       GROUP BY json_extract(entry.value, '$.role_id') ORDER BY given DESC`,
    ),
    env.DB.prepare(
      `SELECT strftime('%Y-%m-%d', at / 1000, 'unixepoch') AS day, entry, outcome, COUNT(*) AS count
       FROM join_events WHERE at >= ? GROUP BY day, entry, outcome ORDER BY day, entry, outcome`,
    ).bind(since),
  ]);
  return {
    linked_members: (linked.results[0] as { n: number } | undefined)?.n ?? 0,
    members_by_role: byRole.results as Stats["members_by_role"],
    extra_roles_given: extras.results as Stats["extra_roles_given"],
    joins_by_day: joins.results as Stats["joins_by_day"],
  };
}
