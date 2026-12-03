import { getMember, removeRole, addRole } from "./discord";
import { DAY, MINUTE, log, type Deps, type Env } from "./env";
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

// Gives the member the one tier role their counts earn and takes off every
// other tier role. It works from the roles Discord says they hold, so it also
// repairs roles changed by hand. A member who isn't in the server, or hasn't
// accepted the rules, is left due: every run for the first day after linking,
// then daily.
export async function applyTier(env: Env, deps: Deps, link: LinkRow, tiers: readonly Tier[]): Promise<ApplyOutcome> {
  const now = deps.now();
  try {
    const member = await getMember(env, deps, link.discord_id);
    if (member === null || member.pending) {
      const retryIn = now - link.linked_at < DAY ? RETRY_SOON_MS : DAY;
      await scheduleApply(env, link.discord_id, now + retryIn);
      link.apply_due_at = now + retryIn;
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
// also tries the GitHub Linked badge. Best effort: Discord may refuse to remove
// a role that has link requirements, and the link goes away regardless.
export async function stripTierRoles(
  env: Env,
  deps: Deps,
  link: LinkRow,
  tiers: readonly Tier[],
  includeBadge: boolean,
): Promise<void> {
  try {
    const member = await getMember(env, deps, link.discord_id);
    if (member === null) return;
    const managed = tierRoleIds(tiers, link);
    for (const role of member.roles) {
      if (managed.has(role)) await removeRole(env, deps, link.discord_id, role);
    }
    if (includeBadge && env.BADGE_ROLE_ID && member.roles.includes(env.BADGE_ROLE_ID)) {
      try {
        await removeRole(env, deps, link.discord_id, env.BADGE_ROLE_ID);
      } catch (error) {
        log("badge_removal_refused", { error: String(error) });
      }
    }
  } catch (error) {
    log("strip_roles_failed", { error: String(error) });
  }
}
