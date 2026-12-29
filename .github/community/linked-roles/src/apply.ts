import { DiscordError, getMember, removeRole, addRole, type Member } from "./discord";
import { DAY, HOUR, MINUTE, log, type Deps, type Env } from "./env";
import {
  dropExtraEntries,
  markApplied,
  parseExtraState,
  recordGivenExtra,
  scheduleApply,
  scheduleWait,
  type ExtraEntry,
  type LinkRow,
} from "./store";
import { earnedExtras, pickTier, type ExtraRole, type Tier } from "./tier";

export type ApplyOutcome = "applied" | "not_member" | "screening" | "failed";

// Due again by the next five-minute cron run.
const RETRY_SOON_MS = 4 * MINUTE;

// The tier roles, plus the role this member was last given in case its tier
// row has since been deleted. Never an extra role.
function tierRoleIds(tiers: readonly Tier[], link: LinkRow, extras: readonly ExtraRole[]): Set<string> {
  const ids = new Set(tiers.map((tier) => tier.role_id));
  if (link.applied_role_id) ids.add(link.applied_role_id);
  for (const extra of extras) ids.delete(extra.role_id);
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

// Discord refusing a change to one role, for instance one ranked above the
// bot, rather than failing for everyone.
function refused(error: unknown): boolean {
  return error instanceof DiscordError && [400, 403, 404].includes(error.status);
}

// Sets the extra roles and returns the new record of them.
// - Earned, and the member already holds it with no entry: recorded as given by hand.
// - Earned, not held, no entry: the bot adds it.
// - An entry, and the member no longer holds it: if they joined the server
//   after the entry, they left and came back, and the bot adds it again, even
//   if a person had taken it off. Otherwise a person took it off, and it stays
//   off for the life of the link.
// - No longer earned (the row was deleted or its threshold raised): the bot
//   removes it only if its entry says the bot gave it, and drops the entry.
//   An entry saying a person took it off is kept.
// A refusal from Discord is logged and tried again on the member's next
// recheck, not every five minutes. A role the bot gives is recorded the moment
// Discord accepts it, so another change failing later on the run can't lose it.
// `record.state` follows the stored record through those writes, for the
// final save's compare-and-set.
async function applyExtras(
  env: Env,
  deps: Deps,
  link: LinkRow,
  member: Member,
  tiers: readonly Tier[],
  extras: readonly ExtraRole[],
  now: number,
  added: string[],
  record: { state: string },
): Promise<ExtraEntry[]> {
  const earned = earnedExtras(extras, link.opened_prs, link.merged_prs).map((extra) => extra.role_id);
  const entries = new Map(parseExtraState(link.extra_state).map((entry) => [entry.role_id, entry]));
  const kept: ExtraEntry[] = [];

  const give = async (roleId: string, previous: ExtraEntry | undefined) => {
    try {
      await addRole(env, deps, link.discord_id, roleId);
    } catch (error) {
      if (!refused(error)) throw error;
      log("extra_role_refused", { error: String(error) });
      if (previous) kept.push(previous);
      return;
    }
    const entry: ExtraEntry = { role_id: roleId, by: "bot", at: now, off: false };
    const stored = await recordGivenExtra(env, link.discord_id, entry);
    // The record is followed only if nothing else changed it since this apply
    // last knew it. Otherwise the final save is refused and the link made due.
    if (stored !== null && stored.before === record.state) record.state = stored.after;
    kept.push(entry);
    added.push(roleId);
  };

  for (const roleId of earned) {
    const entry = entries.get(roleId);
    const holds = member.roles.includes(roleId);
    if (entry === undefined) {
      if (holds) kept.push({ role_id: roleId, by: "hand", at: now, off: false });
      else await give(roleId, undefined);
    } else if (holds) {
      // Held again after a rejoin, as when a moderator gives it back: the
      // rejoin is now seen, so a removal after this one is a person's.
      kept.push(member.joinedAt !== null && member.joinedAt > entry.at ? { ...entry, at: now } : entry);
    } else if (member.joinedAt !== null && member.joinedAt > entry.at) {
      // Rejoining takes every role away, so the bot can't tell why this one
      // went. It gives it back, even after a removal by a person.
      await give(roleId, entry);
    } else if (entry.off) {
      kept.push(entry);
    } else {
      kept.push({ ...entry, off: true });
    }
  }

  for (const entry of entries.values()) {
    if (earned.includes(entry.role_id)) continue;
    // A role that has since become a tier is the tier's to set, so its entry goes.
    if (tiers.some((tier) => tier.role_id === entry.role_id)) continue;
    // A removal by a person is kept, so the role stays off if it's earned again later.
    if (entry.off) {
      kept.push(entry);
      continue;
    }
    if (entry.by !== "bot" || !member.roles.includes(entry.role_id)) continue;
    try {
      await removeRole(env, deps, link.discord_id, entry.role_id);
    } catch (error) {
      if (!refused(error)) throw error;
      log("extra_role_refused", { error: String(error) });
      kept.push(entry);
    }
  }
  return kept;
}

// Gives the member the one tier role their counts earn and takes off every
// other tier role, then sets their extra roles. It works from the roles
// Discord says they hold, so it also repairs tier roles changed by hand.
// `added` collects the extra roles the bot gave on this run, and
// `refusedTiers` the tier role Discord wouldn't give.
export async function applyTier(
  env: Env,
  deps: Deps,
  link: LinkRow,
  tiers: readonly Tier[],
  extras: readonly ExtraRole[],
  added: string[] = [],
  refusedTiers: string[] = [],
): Promise<ApplyOutcome> {
  const now = deps.now();
  try {
    const member = await getMember(env, deps, link.discord_id);
    if (member === null || member.pending) {
      const dueAt = now + waitForMember(link, now);
      await scheduleWait(env, link.discord_id, link.github_id, link.linked_at, dueAt, now);
      link.apply_due_at = dueAt;
      link.waiting_since ??= now;
      return member === null ? "not_member" : "screening";
    }

    const target = pickTier(tiers, link.opened_prs, link.merged_prs)?.role_id ?? null;
    const managed = tierRoleIds(tiers, link, extras);
    // Discord refusing a tier role, for instance one ranked above the bot, won't
    // change on its own, so it waits for the member's next recheck rather than
    // keeping them due every five minutes. Returns whether the change was made.
    const change = async (apply: () => Promise<void>): Promise<boolean> => {
      try {
        await apply();
        return true;
      } catch (error) {
        if (!refused(error)) throw error;
        log("tier_role_refused", { error: String(error) });
        return false;
      }
    };
    if (target !== null && !member.roles.includes(target)) {
      if (!(await change(() => addRole(env, deps, link.discord_id, target)))) refusedTiers.push(target);
    }
    // A deleted tier's role is known only as the role last given, so while
    // Discord won't take it off it stays the one recorded, for the next recheck
    // and for unlinking. Roles still in the tiers table are always managed.
    let applied = target;
    for (const role of member.roles) {
      if (role === target || !managed.has(role)) continue;
      const removed = await change(() => removeRole(env, deps, link.discord_id, role));
      if (!removed && role === link.applied_role_id && !tiers.some((tier) => tier.role_id === role)) applied = role;
    }
    const record = { state: link.extra_state };
    const extraState = JSON.stringify(await applyExtras(env, deps, link, member, tiers, extras, now, added, record));
    if (await markApplied(env, link.discord_id, link.github_id, link.linked_at, applied, extraState, record.state)) {
      link.applied_role_id = applied;
      link.extra_state = extraState;
      link.apply_due_at = null;
      link.waiting_since = null;
    } else {
      // A relink replaced the link, or another apply changed this member's
      // record, since this one read it. Nothing is saved, and the link is made
      // due, so the next run sets everything again from the stored record. A
      // relink's own apply is already due, and this write then matches nothing.
      log("apply_superseded", {});
      await scheduleApply(env, link.discord_id, link.github_id, now);
      link.apply_due_at = now;
    }
    return "applied";
  } catch (error) {
    log("apply_failed", { error: String(error) });
    await scheduleApply(env, link.discord_id, link.github_id, now + RETRY_SOON_MS);
    link.apply_due_at = now + RETRY_SOON_MS;
    return "failed";
  }
}

export interface StripResult {
  // False if one of the roles couldn't be taken off.
  done: boolean;
  // The roles taken off, which a move that stops partway gives back.
  removed: string[];
}

// Takes the tier roles, and the extra roles the bot gave, off a member whose
// link is going away, and on a move also the GitHub Linked badge. The badge is
// best effort: Discord may refuse to remove a role that has link
// requirements. An extra role the member already had, or that a person took
// off, is left alone.
export async function stripTierRoles(
  env: Env,
  deps: Deps,
  link: LinkRow,
  tiers: readonly Tier[],
  extras: readonly ExtraRole[],
  includeBadge: boolean,
): Promise<StripResult> {
  let roles: string[];
  const removed: string[] = [];
  try {
    const member = await getMember(env, deps, link.discord_id);
    if (member === null) return { done: true, removed };
    roles = member.roles;
    const managed = tierRoleIds(tiers, link, extras);
    for (const entry of parseExtraState(link.extra_state)) {
      if (entry.by === "bot" && !entry.off) managed.add(entry.role_id);
    }
    for (const role of roles) {
      if (!managed.has(role)) continue;
      await removeRole(env, deps, link.discord_id, role);
      removed.push(role);
    }
  } catch (error) {
    log("strip_roles_failed", { error: String(error) });
    return { done: false, removed };
  }
  if (includeBadge && env.BADGE_ROLE_ID && roles.includes(env.BADGE_ROLE_ID)) {
    try {
      await removeRole(env, deps, link.discord_id, env.BADGE_ROLE_ID);
    } catch (error) {
      log("badge_removal_refused", { error: String(error) });
    }
  }
  return { done: true, removed };
}

// A move that stopped partway, with the link still on `link`, gives back what
// it took off. The link is also made due, so the next cron run sets anything
// it couldn't give back. An extra role the bot gave that couldn't be given
// back loses its entry, so that run gives it again as the bot's instead of
// reading it as a removal by a person.
export async function restoreAfterAbortedMove(
  env: Env,
  deps: Deps,
  link: LinkRow,
  removed: readonly string[],
  now: number,
): Promise<void> {
  try {
    const lost: string[] = [];
    for (const role of removed) {
      try {
        await addRole(env, deps, link.discord_id, role);
      } catch (error) {
        log("restore_role_failed", { error: String(error) });
        lost.push(role);
      }
    }
    const given = parseExtraState(link.extra_state).filter((entry) => entry.by === "bot" && !entry.off);
    const lostExtras = lost.filter((role) => given.some((entry) => entry.role_id === role));
    if (lostExtras.length > 0) await dropExtraEntries(env, link.discord_id, link.github_id, lostExtras);
    await scheduleApply(env, link.discord_id, link.github_id, now);
  } catch (error) {
    log("restore_after_move_failed", { error: String(error) });
  }
}
