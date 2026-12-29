import { applyTier } from "./apply";
import { HOUR, MINUTE, log, type Deps, type Env } from "./env";
import { countPrs, installationToken, userById } from "./github";
import { deferRecount, getExtraRoles, getTiers, saveCounts, selectBatch, type LinkRow } from "./store";

// Workers Free allows 50 outbound requests per run. A member costs up to 7: a
// user lookup, two searches, a member read and up to three role changes. With
// a token re-mint, 6 members fit. An extra role earned on this run, such as
// Contributor, costs one more: 8 each, 49 with a re-mint. Someone given extra
// tier roles by hand, or earning a second extra role on the same run, costs one
// more request for each. If a run goes over the limit, the requests that fail
// are retried on a later run.
const MAX_BATCH = 6;

export function batchSize(env: Env): number {
  const configured = Number.parseInt(env.SYNC_BATCH_SIZE, 10);
  if (!Number.isFinite(configured) || configured < 1) return 5;
  return Math.min(configured, MAX_BATCH);
}

// A webhook's dirty mark lapses after an hour, even if no higher count shows
// up.
function dirtyLapsed(row: LinkRow, now: number): boolean {
  return row.dirty_since !== null && now - row.dirty_since > HOUR;
}

// Counts only go up: GitHub's search index can lag a merge, and a search that
// comes back lower never takes a role away. Returns false if the member linked
// a different GitHub account while this one was counted: nothing is saved, and
// the new link's own apply is already due.
async function recount(env: Env, deps: Deps, token: string, row: LinkRow, now: number): Promise<boolean> {
  const user = await userById(deps, token, row.github_id);
  let { github_login: login, opened_prs: opened, merged_prs: merged } = row;
  // A deleted account keeps its counts. Its old login may belong to someone
  // else by now, so it isn't searched.
  if (user !== null) {
    login = user.login;
    const counts = await countPrs(deps, token, env.GITHUB_REPO, login);
    opened = Math.max(opened, counts.opened);
    merged = Math.max(merged, counts.merged);
  }
  // A mark a merge set waits for the merged count. One an opened PR set waits
  // for either count, since the opened PR may also have merged by now.
  const awaited = row.dirty_merge ? merged > row.merged_prs : opened > row.opened_prs || merged > row.merged_prs;
  const clearDirty = row.dirty_since !== null && (awaited || dirtyLapsed(row, now));
  const stored = await saveCounts(env, row.discord_id, row.github_id, {
    login,
    opened,
    merged,
    syncedAt: now,
    clearDirty,
    observedMerge: row.dirty_merge ?? 0,
    mergedRose: merged > row.merged_prs,
  });
  if (stored === null) return false;
  row.github_login = login;
  // Higher than this search's if a relink to the same account saved more meanwhile.
  row.opened_prs = stored.opened;
  row.merged_prs = stored.merged;
  row.synced_at = now;
  row.dirty_since = stored.dirtySince;
  row.dirty_merge = stored.dirtyMerge;
  return true;
}

export interface CronReport {
  members: number;
  recounted: number;
  applied: number;
}

// Every five minutes: keep the installation token fresh, then recount members
// with new PRs, set roles that are due, and recount anyone not checked for a
// day, up to the batch size. Members who aren't in the server, or haven't
// accepted the rules, are recounted only when a PR arrives.
export async function runCron(env: Env, deps: Deps): Promise<CronReport> {
  const now = deps.now();
  let token: string | null = null;
  try {
    token = await installationToken(env, deps, 10 * MINUTE);
  } catch (error) {
    log("installation_token_failed", { error: String(error) });
  }

  const tiers = await getTiers(env);
  const extras = await getExtraRoles(env);
  const batch = await selectBatch(env, now, batchSize(env), { recount: token !== null });
  const report: CronReport = { members: batch.length, recounted: 0, applied: 0 };
  for (const { kind, row } of batch) {
    if (kind !== "due" && token !== null) {
      try {
        if (!(await recount(env, deps, token, row, now))) {
          log("recount_superseded", {});
          continue;
        }
        report.recounted++;
      } catch (error) {
        log("recount_failed", { error: String(error) });
        await deferRecount(env, row.discord_id, row.github_id, now, dirtyLapsed(row, now), row.dirty_merge ?? 0);
        // A role that was already due is still set, from the stored counts.
        if (row.apply_due_at === null || row.apply_due_at > now) continue;
      }
    }
    if ((await applyTier(env, deps, row, tiers, extras)) === "applied") report.applied++;
  }
  log("cron_done", { ...report });
  return report;
}
