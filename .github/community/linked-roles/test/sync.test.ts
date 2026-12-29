import { env } from "cloudflare:workers";
import { beforeEach, describe, expect, it } from "vitest";
import { DAY, HOUR, MINUTE } from "../src/env";
import { markDirty, saveLink, selectBatch, type LinkRow } from "../src/store";
import { batchSize, runCron } from "../src/sync";
import {
  allLinks,
  CONTRIBUTOR,
  insertLink,
  linkThroughWeb,
  makeWorld,
  resetDb,
  seedExtraRoles,
  seedTiers,
  type World,
} from "./helpers";

let world: World;

beforeEach(async () => {
  await resetDb();
  await seedTiers();
  world = await makeWorld();
});

async function linked(
  discordId: string,
  githubId: number,
  counts: { opened: number; merged: number },
  row: Partial<LinkRow> = {},
  roles: string[] = [],
): Promise<void> {
  world.github.users.set(githubId, { login: `user${githubId}`, ...counts });
  world.discord.members.set(discordId, { roles, pending: false });
  await insertLink(
    {
      discord_id: discordId,
      github_id: githubId,
      github_login: `user${githubId}`,
      opened_prs: counts.opened,
      merged_prs: counts.merged,
      ...row,
    },
    world.clock.now,
  );
}

async function link(discordId: string): Promise<LinkRow | undefined> {
  return (await allLinks()).find((row) => row.discord_id === discordId);
}

describe("tier changes", () => {
  it("moves a member to a tier added as a row, with no code change", async () => {
    await linked("d1", 201, { opened: 70, merged: 60 }, { applied_role_id: "role-merged-25" }, ["role-merged-25"]);

    await env.DB.prepare(
      "INSERT INTO tiers (role_id, name, min_opened, min_merged) VALUES ('role-merged-50', '50+ Merged PRs', 1, 50)",
    ).run();
    expect((await link("d1"))?.apply_due_at).toBe(0);
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged-50"]);
    expect((await link("d1"))?.applied_role_id).toBe("role-merged-50");
    expect(world.net.count("GET", /search\/issues/)).toBe(0);
  });

  it("moves holders of a deleted tier to the next tier down", async () => {
    await linked("d1", 202, { opened: 12, merged: 12 }, { applied_role_id: "role-merged-10" }, ["role-merged-10"]);

    await env.DB.prepare("DELETE FROM tiers WHERE role_id = 'role-merged-10'").run();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);
  });

  it("keeps a deleted tier's role it couldn't take off, and takes it off at the next daily recheck", async () => {
    await linked("d1", 205, { opened: 12, merged: 12 }, { applied_role_id: "role-merged-10" }, ["role-merged-10"]);
    world.discord.refusedRoles.add("role-merged-10");

    await env.DB.prepare("DELETE FROM tiers WHERE role_id = 'role-merged-10'").run();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged-10", "role-merged-5"]);
    expect((await link("d1"))?.applied_role_id).toBe("role-merged-10");
    expect((await link("d1"))?.apply_due_at).toBeNull();

    world.discord.refusedRoles.clear();
    world.clock.advance(DAY + MINUTE);
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);
    expect((await link("d1"))?.applied_role_id).toBe("role-merged-5");
  });

  it("reconciles a member holding two tier roles to exactly one", async () => {
    await linked(
      "d1",
      203,
      { opened: 3, merged: 1 },
      { applied_role_id: "role-merged", apply_due_at: 0 },
      ["role-merged", "role-merged-10", "unrelated"],
    );

    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged", "unrelated"]);
  });

  it("gives no role to a member who hasn't accepted the rules, and keeps it due", async () => {
    await linked("d1", 204, { opened: 2, merged: 1 }, { apply_due_at: 0 });
    world.discord.members.set("d1", { roles: [], pending: true });

    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual([]);
    expect((await link("d1"))?.apply_due_at).toBe(world.clock.now + 4 * MINUTE);
  });
});

describe("the batch", () => {
  it("takes dirty rows, then due roles, then day-old counts, and stops at the batch size", async () => {
    const now = world.clock.now;
    await linked("stale-older", 301, { opened: 1, merged: 0 }, { synced_at: now - 3 * DAY });
    await linked("stale-newer", 302, { opened: 1, merged: 0 }, { synced_at: now - 2 * DAY });
    await linked("due", 303, { opened: 1, merged: 0 }, { apply_due_at: now - MINUTE });
    await linked("due-later", 304, { opened: 1, merged: 0 }, { apply_due_at: now + MINUTE });
    await linked("dirty-synced-1h", 305, { opened: 1, merged: 0 }, { dirty_since: now - MINUTE, synced_at: now - HOUR });
    await linked("dirty-synced-2h", 306, { opened: 1, merged: 0 }, { dirty_since: now, synced_at: now - 2 * HOUR });
    await linked("fresh", 307, { opened: 1, merged: 0 });

    const batch = await selectBatch(world.env, now, 4, { recount: true });
    expect(batch.map((item) => [item.kind, item.row.discord_id])).toEqual([
      ["dirty", "dirty-synced-2h"],
      ["dirty", "dirty-synced-1h"],
      ["due", "due"],
      ["stale", "stale-older"],
    ]);

    const report = await runCron({ ...world.env, SYNC_BATCH_SIZE: "4" }, world.deps);
    expect(report).toEqual({ members: 4, recounted: 3, applied: 4 });
    expect((await link("stale-newer"))?.synced_at).toBe(now - 2 * DAY);
    expect((await link("stale-older"))?.synced_at).toBe(now);
  });

  it("keeps one slot for a due role when members with new PRs would fill the batch", async () => {
    const now = world.clock.now;
    for (const [index, id] of ["dirty-1", "dirty-2", "dirty-3"].entries()) {
      await linked(id, 310 + index, { opened: 1, merged: 0 }, { dirty_since: now, synced_at: now - HOUR + index });
    }
    await linked("due", 314, { opened: 1, merged: 0 }, { apply_due_at: 0 });

    const batch = await selectBatch(world.env, now, 2, { recount: true });

    expect(batch.map((item) => [item.kind, item.row.discord_id])).toEqual([
      ["dirty", "dirty-1"],
      ["due", "due"],
    ]);
  });

  it("caps the batch at what fits in one run's requests", () => {
    expect(batchSize({ ...world.env, SYNC_BATCH_SIZE: "50" })).toBe(6);
    expect(batchSize({ ...world.env, SYNC_BATCH_SIZE: "nonsense" })).toBe(5);
    expect(batchSize({ ...world.env, SYNC_BATCH_SIZE: "2" })).toBe(2);
  });
});

describe("recounts", () => {
  it("never lowers a stored count", async () => {
    const now = world.clock.now;
    await linked(
      "d1",
      401,
      { opened: 30, merged: 26 },
      { applied_role_id: "role-merged-25", synced_at: now - 2 * DAY },
      ["role-merged-25"],
    );
    world.github.users.set(401, { login: "user401", opened: 3, merged: 2 });

    await runCron(world.env, world.deps);

    expect(await link("d1")).toMatchObject({ opened_prs: 30, merged_prs: 26, synced_at: now });
    expect(world.discord.roles("d1")).toEqual(["role-merged-25"]);
  });

  it("keeps a member dirty until the new PR shows up in search", async () => {
    const now = world.clock.now;
    await linked("d1", 402, { opened: 1, merged: 0 }, { dirty_since: now, applied_role_id: "role-opened" }, [
      "role-opened",
    ]);

    await runCron(world.env, world.deps);
    expect((await link("d1"))?.dirty_since).toBe(now);

    world.github.users.set(402, { login: "user402", opened: 1, merged: 1 });
    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);

    expect((await link("d1"))?.dirty_since).toBeNull();
    expect(world.discord.roles("d1")).toEqual(["role-merged"]);
  });

  it("keeps a merge's mark when only the opened count rises, until the merge shows up in search", async () => {
    const now = world.clock.now;
    await linked("d1", 404, { opened: 3, merged: 1 }, { dirty_since: now, dirty_merge: 1, applied_role_id: "role-merged" }, [
      "role-merged",
    ]);
    // Search shows another PR the member opened, but not the merge yet.
    world.github.users.set(404, { login: "user404", opened: 4, merged: 1 });

    await runCron(world.env, world.deps);
    expect(await link("d1")).toMatchObject({ opened_prs: 4, merged_prs: 1, dirty_since: now, dirty_merge: 1 });

    world.github.users.set(404, { login: "user404", opened: 4, merged: 5 });
    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);

    expect(await link("d1")).toMatchObject({ merged_prs: 5, dirty_since: null, dirty_merge: 0 });
    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);
  });

  it("keeps a merge's mark that arrives while an opened PR's recount runs", async () => {
    const now = world.clock.now;
    await linked("d1", 406, { opened: 3, merged: 1 }, { dirty_since: now });
    world.github.users.set(406, { login: "user406", opened: 4, merged: 1 });
    // A merge's webhook lands while the cron is still counting.
    world.github.afterSearch = async () => {
      await markDirty(world.env, 406, world.clock.now, true);
    };

    await runCron(world.env, world.deps);

    expect(await link("d1")).toMatchObject({ opened_prs: 4, dirty_since: now, dirty_merge: 1 });
  });

  it("clears an opened PR's mark once the opened count rises", async () => {
    const now = world.clock.now;
    await linked("d1", 405, { opened: 3, merged: 1 }, { dirty_since: now });
    world.github.users.set(405, { login: "user405", opened: 4, merged: 1 });

    await runCron(world.env, world.deps);

    expect(await link("d1")).toMatchObject({ opened_prs: 4, dirty_since: null, dirty_merge: 0 });
  });

  it("drops a dirty mark after an hour even if the count never rises", async () => {
    const now = world.clock.now;
    await linked("d1", 403, { opened: 1, merged: 0 }, { dirty_since: now - HOUR - MINUTE });

    await runCron(world.env, world.deps);

    expect((await link("d1"))?.dirty_since).toBeNull();
  });

  it("follows a GitHub rename, and doesn't search the old login of a deleted account", async () => {
    const now = world.clock.now;
    await linked("renamed", 404, { opened: 1, merged: 0 }, { synced_at: now - 2 * DAY });
    world.github.users.set(404, { login: "new-name", opened: 2, merged: 0 });
    await linked("deleted", 405, { opened: 4, merged: 2 }, { synced_at: now - 2 * DAY });
    world.github.users.delete(405);

    await runCron(world.env, world.deps);

    expect(await link("renamed")).toMatchObject({ github_login: "new-name", opened_prs: 2 });
    expect(await link("deleted")).toMatchObject({ github_login: "user405", opened_prs: 4, merged_prs: 2, synced_at: now });
    expect(world.net.calls.some((call) => decodeURIComponent(call.url).includes("author:user405"))).toBe(false);
  });

  it("checks someone outside the server every run for an hour, then less often, then daily", async () => {
    const now = world.clock.now;
    await linked("ghost", 406, { opened: 1, merged: 0 }, { apply_due_at: 0, linked_at: now });
    world.discord.members.delete("ghost");
    const dueAfter = async (sinceLinked: number) => {
      world.clock.now = now + sinceLinked;
      await env.DB.prepare("UPDATE links SET apply_due_at = 0, synced_at = ?").bind(world.clock.now).run();
      await runCron(world.env, world.deps);
      return ((await link("ghost"))?.apply_due_at ?? 0) - world.clock.now;
    };

    expect(await dueAfter(0)).toBe(4 * MINUTE);
    expect(await dueAfter(50 * MINUTE)).toBe(4 * MINUTE);
    expect(await dueAfter(2 * HOUR)).toBe(HOUR);
    expect(await dueAfter(3 * DAY)).toBe(DAY);
  });

  it("moves a member whose recount keeps failing to the back, so others are still recounted", async () => {
    const now = world.clock.now;
    await linked("failing", 407, { opened: 1, merged: 0 }, { dirty_since: now, synced_at: now - 2 * HOUR });
    await linked("other", 408, { opened: 1, merged: 0 }, { dirty_since: now, synced_at: now - HOUR }, ["role-opened"]);
    world.github.users.set(408, { login: "user408", opened: 1, merged: 1 });
    world.net.on("GET", /^https:\/\/api\.github\.com\/user\/407$/, () => Response.json({ message: "down" }, { status: 502 }));
    const env1 = { ...world.env, SYNC_BATCH_SIZE: "1" };

    expect(await runCron(env1, world.deps)).toEqual({ members: 1, recounted: 0, applied: 0 });
    expect(await link("failing")).toMatchObject({ synced_at: now, dirty_since: now });

    world.clock.advance(5 * MINUTE);
    expect(await runCron(env1, world.deps)).toEqual({ members: 1, recounted: 1, applied: 1 });
    expect(await link("other")).toMatchObject({ merged_prs: 1, dirty_since: null });
    expect(world.discord.roles("other")).toEqual(["role-merged"]);

    world.clock.advance(HOUR);
    await runCron(env1, world.deps);
    expect((await link("failing"))?.dirty_since).toBeNull();
  });

  it("drops a recount that a relink to another GitHub account overtook, and sets the new link's role", async () => {
    await linked("d1", 210, { opened: 26, merged: 25 }, { dirty_since: world.clock.now, apply_due_at: 0 });
    world.github.users.set(211, { login: "user211", opened: 0, merged: 0 });
    let relinked = false;
    world.net.on("GET", /^https:\/\/api\.github\.com\/search\/issues\?/, async (_request, url) => {
      // The member finishes relinking to a new account while the old one's PRs are counted.
      if (!relinked) {
        relinked = true;
        await saveLink(world.env, {
          discordId: "d1",
          githubId: 211,
          githubLogin: "user211",
          opened: 0,
          merged: 0,
          now: world.clock.now,
          dirty: false,
        });
      }
      const merged = (url.searchParams.get("q") ?? "").includes("is:merged");
      return Response.json({ total_count: merged ? 25 : 26, incomplete_results: false, items: [] });
    });

    await runCron(world.env, world.deps);

    expect(await link("d1")).toMatchObject({ github_id: 211, github_login: "user211", opened_prs: 0, merged_prs: 0 });
    expect(world.discord.roles("d1")).toEqual([]);
    expect((await link("d1"))?.apply_due_at).toBe(world.clock.now);

    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual([]);
    expect(world.net.count("PUT", /\/roles\//)).toBe(0);
  });

  it("sets the role from the stored counts when a relink to the same account saved more during a lagging search", async () => {
    await linked("d1", 212, { opened: 5, merged: 4 }, { dirty_since: world.clock.now, applied_role_id: "role-merged" }, [
      "role-merged",
    ]);
    let relinked = false;
    world.net.on("GET", /^https:\/\/api\.github\.com\/search\/issues\?/, async (_request, url) => {
      // The member relinks the same account, which saves 7 merged, while this search still says 4.
      if (!relinked) {
        relinked = true;
        await saveLink(world.env, {
          discordId: "d1",
          githubId: 212,
          githubLogin: "user212",
          opened: 8,
          merged: 7,
          now: world.clock.now,
          dirty: false,
        });
      }
      const merged = (url.searchParams.get("q") ?? "").includes("is:merged");
      return Response.json({ total_count: merged ? 4 : 5, incomplete_results: false, items: [] });
    });

    await runCron(world.env, world.deps);

    expect(await link("d1")).toMatchObject({ opened_prs: 8, merged_prs: 7, applied_role_id: "role-merged-5" });
    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);
  });

  it("still sets a due role when the member's recount fails", async () => {
    await linked("d1", 409, { opened: 1, merged: 1 }, { dirty_since: world.clock.now, apply_due_at: 0 });
    world.github.searchFailure = 503;

    const report = await runCron(world.env, world.deps);

    expect(report).toEqual({ members: 1, recounted: 0, applied: 1 });
    expect(world.discord.roles("d1")).toEqual(["role-merged"]);
  });
});

describe("members the bot is waiting for", () => {
  const memberReads = (discordId: string) => world.net.count("GET", new RegExp(`/guilds/guild-1/members/${discordId}$`));
  const githubReads = () => world.net.count("GET", /^https:\/\/api\.github\.com\/(user\/\d+$|search\/issues\?)/);

  it("costs a member who left one member read a day and no GitHub request", async () => {
    const start = world.clock.now;
    await linked(
      "gone",
      601,
      { opened: 3, merged: 1 },
      {
        applied_role_id: "role-merged",
        linked_at: start - 30 * DAY,
        synced_at: start - 5 * DAY,
        waiting_since: start - 5 * DAY,
        apply_due_at: start,
      },
    );
    world.discord.members.delete("gone");

    // A run every six hours for 10 days: each daily check falls on one.
    for (let hour = 0; hour < 10 * 24; hour += 6) {
      world.clock.now = start + hour * HOUR;
      await runCron(world.env, world.deps);
    }

    expect(memberReads("gone")).toBe(10);
    expect(githubReads()).toBe(0);
  });

  it("checks a long-time member who just left again a day later, and daily after that", async () => {
    const now = world.clock.now;
    await linked(
      "leaver",
      602,
      { opened: 3, merged: 1 },
      { applied_role_id: "role-merged", linked_at: now - 365 * DAY, synced_at: now - DAY - MINUTE },
      ["role-merged"],
    );
    world.discord.members.delete("leaver");

    await runCron(world.env, world.deps);
    expect((await link("leaver"))?.apply_due_at).toBe(now + DAY);

    for (const minutes of [5, 12 * 60, 24 * 60, 24 * 60 + 5, 48 * 60]) {
      world.clock.now = now + minutes * MINUTE;
      await runCron(world.env, world.deps);
    }

    expect(memberReads("leaver")).toBe(3);
    // Only the recount that found them gone.
    expect(githubReads()).toBe(3);
    expect((await link("leaver"))?.apply_due_at).toBe(now + 3 * DAY);
  });

  it("records once when the waiting started, and later checks don't move it", async () => {
    const now = world.clock.now;
    await linked("gone", 603, { opened: 1, merged: 0 }, { linked_at: now - 30 * DAY, apply_due_at: 0 });
    world.discord.members.delete("gone");

    await runCron(world.env, world.deps);
    expect((await link("gone"))?.waiting_since).toBe(now);

    for (const day of [1, 2, 3]) {
      world.clock.now = now + day * DAY;
      await runCron(world.env, world.deps);
    }

    expect(memberReads("gone")).toBe(4);
    expect((await link("gone"))?.waiting_since).toBe(now);
  });

  it("gives a quiet rejoin their roles back from the stored counts at the next check, then recounts them", async () => {
    await seedExtraRoles();
    const now = world.clock.now;
    const given = [{ role_id: CONTRIBUTOR.role_id, by: "bot", at: now - 30 * DAY, off: false }];
    await linked(
      "d1",
      604,
      { opened: 8, merged: 7 },
      {
        applied_role_id: "role-merged-5",
        extra_state: JSON.stringify(given),
        linked_at: now - 60 * DAY,
        synced_at: now - 3 * DAY,
        waiting_since: now - 3 * DAY,
        apply_due_at: now + HOUR,
      },
    );
    // PRs merged while they were away, and no webhook reached the Worker.
    world.github.users.set(604, { login: "user604", opened: 11, merged: 10 });
    // They come back with no roles, since Discord gives none back.
    world.discord.members.set("d1", { roles: [], pending: false, joinedAt: now });

    world.clock.now = now + HOUR;
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-5"]);
    expect(await link("d1")).toMatchObject({ merged_prs: 7, waiting_since: null, apply_due_at: null });

    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);

    expect(await link("d1")).toMatchObject({ merged_prs: 10, synced_at: world.clock.now });
    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-10"]);
  });

  it("gives a member who rejoins and opens a PR their roles on the next run, before their check is due", async () => {
    const now = world.clock.now;
    await linked(
      "d1",
      605,
      { opened: 1, merged: 0 },
      {
        applied_role_id: "role-opened",
        linked_at: now - 60 * DAY,
        synced_at: now - 3 * DAY,
        waiting_since: now - 3 * DAY,
        apply_due_at: now + 20 * HOUR,
      },
    );
    world.discord.members.set("d1", { roles: [], pending: false, joinedAt: now });
    world.github.users.set(605, { login: "user605", opened: 2, merged: 0 });
    await markDirty(world.env, 605, now, false);

    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-opened"]);
    expect(await link("d1")).toMatchObject({
      opened_prs: 2,
      dirty_since: null,
      waiting_since: null,
      apply_due_at: null,
    });
  });

  it("starts over when someone outside the server signs in again: every run for the first hour", async () => {
    const now = world.clock.now;
    await linked(
      "d1",
      606,
      { opened: 1, merged: 0 },
      { linked_at: now - 5 * DAY, waiting_since: now - 5 * DAY, apply_due_at: now + 6 * HOUR },
    );
    world.discord.members.delete("d1");

    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d1", githubUserId: 606 });
    expect((await link("d1"))?.apply_due_at).toBe(now + 4 * MINUTE);

    for (let run = 1; run <= 11; run++) {
      world.clock.advance(5 * MINUTE);
      await runCron(world.env, world.deps);
    }

    expect(memberReads("d1")).toBe(12);
    expect((await link("d1"))?.apply_due_at).toBe(world.clock.now + 4 * MINUTE);
  });

  it("treats someone who hasn't accepted the rules the same, and gives the role at the check after they accept", async () => {
    const now = world.clock.now;
    await linked(
      "d1",
      607,
      { opened: 2, merged: 1 },
      { linked_at: now - 3 * DAY, synced_at: now - 2 * DAY, apply_due_at: 0 },
    );
    world.discord.members.set("d1", { roles: [], pending: true });

    await runCron(world.env, world.deps);
    expect(await link("d1")).toMatchObject({ waiting_since: now, apply_due_at: now + DAY });

    world.discord.members.set("d1", { roles: [], pending: false });
    world.clock.now = now + 12 * HOUR;
    await runCron(world.env, world.deps);
    expect(world.discord.roles("d1")).toEqual([]);

    world.clock.now = now + DAY;
    await runCron(world.env, world.deps);
    expect(world.discord.roles("d1")).toEqual(["role-merged"]);
    expect((await link("d1"))?.waiting_since).toBeNull();
    expect(githubReads()).toBe(0);
  });

  it("takes a waiting member whose check is due as due, and never as stale, however old their counts", async () => {
    const now = world.clock.now;
    await linked(
      "waiting-due",
      608,
      { opened: 1, merged: 0 },
      { waiting_since: now - 5 * DAY, apply_due_at: now - MINUTE, synced_at: now - 30 * DAY },
    );
    await linked(
      "waiting-later",
      609,
      { opened: 1, merged: 0 },
      { waiting_since: now - 5 * DAY, apply_due_at: now + HOUR, synced_at: now - 60 * DAY },
    );
    await linked("stale", 610, { opened: 1, merged: 0 }, { synced_at: now - 2 * DAY });

    const batch = await selectBatch(world.env, now, 5, { recount: true });

    expect(batch.map((item) => [item.kind, item.row.discord_id])).toEqual([
      ["due", "waiting-due"],
      ["stale", "stale"],
    ]);
  });

  it("marks a member who left before waiting was recorded at their next check, and stops their recount", async () => {
    const now = world.clock.now;
    await linked(
      "gone",
      611,
      { opened: 1, merged: 0 },
      { linked_at: now - 30 * DAY, synced_at: now - 2 * HOUR, apply_due_at: now - MINUTE },
    );
    world.discord.members.delete("gone");

    await runCron(world.env, world.deps);
    expect(await link("gone")).toMatchObject({ waiting_since: now, apply_due_at: now + DAY });

    world.clock.now = now + 23 * HOUR;
    await runCron(world.env, world.deps);
    expect(githubReads()).toBe(0);
  });

  it("leaves a new sign-in alone when a check that found the member outside the server writes after it", async () => {
    const now = world.clock.now;
    await linked(
      "d1",
      612,
      { opened: 1, merged: 1 },
      { linked_at: now - 3 * DAY, synced_at: now - HOUR, apply_due_at: now - MINUTE },
    );
    world.discord.members.delete("d1");
    // After the cron reads that they aren't a member, and before it writes,
    // they sign in at /link, which adds them to the server and sets their role.
    world.discord.afterMemberRead = async () => {
      await linkThroughWeb(world, { entry: "link", discordUserId: "d1", githubUserId: 612 });
    };

    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged"]);
    expect(await link("d1")).toMatchObject({ linked_at: now, waiting_since: null, apply_due_at: null });
  });

  it("keeps a newer check's schedule when an apply that read the link before a sign-in saves after it", async () => {
    const now = world.clock.now;
    await linked(
      "d2",
      614,
      { opened: 1, merged: 1 },
      { linked_at: now - 3 * DAY, synced_at: now - HOUR, apply_due_at: now - MINUTE },
    );
    // After this run's apply reads the member, they sign in again with the same
    // GitHub account, and a newer check finds them outside the server and
    // schedules the next one.
    world.discord.afterMemberRead = async () => {
      await env.DB.prepare("UPDATE links SET linked_at = ?, waiting_since = ?, apply_due_at = ? WHERE discord_id = ?")
        .bind(now, now, now + DAY, "d2")
        .run();
    };

    await runCron(world.env, world.deps);
    expect(await link("d2")).toMatchObject({ linked_at: now, waiting_since: now, apply_due_at: now + DAY });

    // That check still comes round, and with the member back it ends the waiting.
    world.clock.now = now + DAY;
    await runCron(world.env, world.deps);
    expect(await link("d2")).toMatchObject({ waiting_since: null, apply_due_at: null });
  });

  it("reads the daily recount through an index that leaves out waiting members", async () => {
    const { results } = await env.DB.prepare(
      `EXPLAIN QUERY PLAN SELECT * FROM links
       WHERE dirty_since IS NULL AND (apply_due_at IS NULL OR apply_due_at > ?) AND synced_at < ?
         AND waiting_since IS NULL
       ORDER BY synced_at LIMIT ?`,
    )
      .bind(0, 0, 5)
      .all<{ detail: string }>();
    expect(results.map((row) => row.detail).join("\n")).toContain("links_recount");
  });

  it("makes a waiting member due once on a tier change, then keeps their daily check", async () => {
    const now = world.clock.now;
    await linked(
      "gone",
      613,
      { opened: 1, merged: 1 },
      {
        applied_role_id: "role-merged",
        linked_at: now - 30 * DAY,
        synced_at: now - 2 * DAY,
        waiting_since: now - 2 * DAY,
        apply_due_at: now + 12 * HOUR,
      },
    );
    world.discord.members.delete("gone");

    await env.DB.prepare(
      "INSERT INTO tiers (role_id, name, min_opened, min_merged) VALUES ('role-merged-50', '50+ Merged PRs', 1, 50)",
    ).run();
    await runCron(world.env, world.deps);
    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);

    expect(memberReads("gone")).toBe(1);
    expect(githubReads()).toBe(0);
    expect(await link("gone")).toMatchObject({ waiting_since: now - 2 * DAY, apply_due_at: now + DAY });
  });
});

describe("the installation token", () => {
  it("is re-minted only when less than ten minutes remain, and stored encrypted", async () => {
    await runCron(world.env, world.deps);
    expect(world.github.installationTokens).toHaveLength(1);

    world.clock.advance(45 * MINUTE);
    await runCron(world.env, world.deps);
    expect(world.github.installationTokens).toHaveLength(1);

    world.clock.advance(6 * MINUTE);
    await runCron(world.env, world.deps);
    expect(world.github.installationTokens).toHaveLength(2);

    const stored = await env.DB.prepare("SELECT value_enc FROM app_tokens").first<{ value_enc: string }>();
    expect(stored?.value_enc).toBeTruthy();
    expect(stored?.value_enc).not.toContain("ghs-");
  });

  it("still sets due roles when GitHub is down", async () => {
    await linked("d1", 501, { opened: 1, merged: 1 }, { apply_due_at: 0 });
    await linked("d2", 502, { opened: 1, merged: 1 }, { synced_at: world.clock.now - 2 * DAY });
    world.net.on("POST", /\/app\/installations\//, () => Response.json({ message: "down" }, { status: 503 }));

    const report = await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged"]);
    expect(report).toEqual({ members: 1, recounted: 0, applied: 1 });
  });

  it("takes only due roles while GitHub is down, so members with new PRs can't block them", async () => {
    await linked("dirty", 503, { opened: 1, merged: 0 }, { dirty_since: world.clock.now });
    await linked("due", 504, { opened: 1, merged: 1 }, { apply_due_at: 0 });
    world.net.on("POST", /\/app\/installations\//, () => Response.json({ message: "down" }, { status: 503 }));

    const report = await runCron({ ...world.env, SYNC_BATCH_SIZE: "1" }, world.deps);

    expect(report).toEqual({ members: 1, recounted: 0, applied: 1 });
    expect(world.discord.roles("due")).toEqual(["role-merged"]);
  });
});
