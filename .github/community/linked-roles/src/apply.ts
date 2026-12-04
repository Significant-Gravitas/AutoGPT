import { getMember, removeRole, addRole } from "./discord";
import { DAY, HOUR, MINUTE, log, type Deps, type Env } from "./env";
import { markApplied, scheduleApply, type LinkRow } from "./store";
import { pickTier, type Tier } from "./tier";

export type ApplyOutcome = "applied" | "not_member" | "screening" | "failed";

// Due again by the next five-minute cron run.
const RETRY_SOON_MS = 4 * MINUTE;

// The tier roles, plus the role this member was last given in case its tier
// row has since been deleted.
function tierRoleIds(tiers: readonly Tier[], link: LinkRow): Set<string> {
  const ids = new Set(tiers.map((tier) => tier.role_id));
  if (link.applied_role_id) ids.add(link.applied_role_id);
  return ids;
}

// Someone who isn't in the server yet, or hasn't accepted the rules, is checked
// every run for the first hour after linking, then after half the time since
// they linked, and daily from the second day.
function waitForMember(link: LinkRow, now: number): number {
  const sinceLinked = now - link.linked_at;
  if (sinceLinked < HOUR) return RETRY_SOON_MS;
  return Math.min(DAY, Math.floor(sinceLinked / 2));
}

// Gives the member the one tier role their counts earn and takes off every
// other tier role. It works from the roles Discord says they hold, so it also
// repairs roles changed by hand.
export async function applyTier(env: Env, deps: Deps, link: LinkRow, tiers: readonly Tier[]): Promise<ApplyOutcome> {
  const now = deps.now();
  try {
    const member = await getMember(env, deps, link.discord_id);
    if (member === null || member.pending) {
      const dueAt = now + waitForMember(link, now);
      await scheduleApply(env, link.discord_id, dueAt);
      link.apply_due_at = dueAt;
      return member === null ? "not_member" : "screening";
    }

    const target = pickTier(tiers, link.opened_prs, link.merged_prs)?.role_id ?? null;
    const managed = tierRoleIds(tiers, link);
    if (target !== null && !member.roles.includes(target)) await addRole(env, deps, link.discord_id, target);
    for (const role of member.roles) {
      if (role !== target && managed.has(role)) await removeRole(env, deps, link.discord_id, role);
    }
    await markApplied(env, link.discord_id, target);
    link.applied_role_id = target;
    link.apply_due_at = null;
    return "applied";
  } catch (error) {
    log("apply_failed", { error: String(error) });
    await scheduleApply(env, link.discord_id, now + RETRY_SOON_MS);
    link.apply_due_at = now + RETRY_SOON_MS;
    return "failed";
  }
}

// Takes the tier roles off a member whose link is going away, and on a move
// also the GitHub Linked badge. Returns false if a tier role couldn't be taken
// off. The badge is best effort: Discord may refuse to remove a role that has
// link requirements.
export async function stripTierRoles(
  env: Env,
  deps: Deps,
  link: LinkRow,
  tiers: readonly Tier[],
  includeBadge: boolean,
): Promise<boolean> {
  let roles: string[];
  try {
    const member = await getMember(env, deps, link.discord_id);
    if (member === null) return true;
    roles = member.roles;
    const managed = tierRoleIds(tiers, link);
    for (const role of roles) {
      if (managed.has(role)) await removeRole(env, deps, link.discord_id, role);
    }
  } catch (error) {
    log("strip_roles_failed", { error: String(error) });
    return false;
  }
  if (includeBadge && env.BADGE_ROLE_ID && roles.includes(env.BADGE_ROLE_ID)) {
    try {
      await removeRole(env, deps, link.discord_id, env.BADGE_ROLE_ID);
    } catch (error) {
      log("badge_removal_refused", { error: String(error) });
    }
  }
  return true;
}
