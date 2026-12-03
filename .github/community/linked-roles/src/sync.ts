import { applyTier } from "./apply";
import { HOUR, MINUTE, log, type Deps, type Env } from "./env";
import { countPrs, installationToken, userById } from "./github";
import { getTiers, saveCounts, selectBatch, type LinkRow } from "./store";

// Workers Free allows 50 outbound requests per run. One member costs at most
// 7 (a user lookup, two searches, a member read and up to three role changes),
// plus one for a token re-mint, so 6 members is the most that fits.
const MAX_BATCH = 6;

export function batchSize(env: Env): number {
  const configured = Number.parseInt(env.SYNC_BATCH_SIZE, 10);
  if (!Number.isFinite(configured) || configured < 1) return 5;
  return Math.min(configured, MAX_BATCH);
}

// Counts only go up: GitHub's search index can lag a merge, and a search that
// comes back lower never takes a role away.
async function recount(env: Env, deps: Deps, token: string, row: LinkRow, now: number): Promise<void> {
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
  const rose = opened > row.opened_prs || merged > row.merged_prs;
  const clearDirty = row.dirty_since !== null && (rose || now - row.dirty_since > HOUR);
  await saveCounts(env, row.discord_id, { login, opened, merged, syncedAt: now, clearDirty });
  row.github_login = login;
  row.opened_prs = opened;
  row.merged_prs = merged;
  row.synced_at = now;
  if (clearDirty) row.dirty_since = null;
}

export interface CronReport {
  members: number;
  recounted: number;
  applied: number;
}

// Every five minutes: keep the installation token fresh, then recount members
// with new PRs, set roles that are due, and recount anyone not checked for a
// day, up to the batch size.
export async function runCron(env: Env, deps: Deps): Promise<CronReport> {
  const now = deps.now();
  let token: string | null = null;
  try {
    token = await installationToken(env, deps, 10 * MINUTE);
  } catch (error) {
    log("installation_token_failed", { error: String(error) });
  }

  const tiers = await getTiers(env);
  const batch = await selectBatch(env, now, batchSize(env));
  const report: CronReport = { members: batch.length, recounted: 0, applied: 0 };
  for (const { kind, row } of batch) {
    if (kind !== "due") {
      if (token === null) continue;
      try {
        await recount(env, deps, token, row, now);
        report.recounted++;
      } catch (error) {
        log("recount_failed", { error: String(error) });
        continue;
      }
    }
    if ((await applyTier(env, deps, row, tiers)) === "applied") report.applied++;
  }
  log("cron_done", { ...report });
  return report;
}
