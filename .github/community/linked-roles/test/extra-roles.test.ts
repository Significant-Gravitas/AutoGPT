import { env } from "cloudflare:workers";
import { beforeEach, describe, expect, it } from "vitest";
import { DAY, HOUR, MINUTE } from "../src/env";
import { applyTier } from "../src/apply";
import { handleRequest } from "../src/index";
import { getExtraRoles, getTiers, parseExtraState, recordGivenExtra, saveLink, type LinkRow } from "../src/store";
import { runCron } from "../src/sync";
import {
  allLinks,
  CONTRIBUTOR,
  insertLink,
  linkThroughWeb,
  makeWorld,
  ORIGIN,
  resetDb,
  seedExtraRoles,
  seedTiers,
  unlinkThroughWeb,
  type World,
} from "./helpers";

const ROLE = CONTRIBUTOR.role_id;
let world: World;

beforeEach(async () => {
  await resetDb();
  await seedTiers();
  await seedExtraRoles();
  world = await makeWorld();
});

// A linked member whose role is due, with these counts and Discord roles.
async function linked(
  discordId: string,
  githubId: number,
  merged: number,
  roles: string[] = [],
  row: Partial<LinkRow> = {},
): Promise<void> {
  world.github.users.set(githubId, { login: `user${githubId}`, opened: merged + 1, merged });
  world.discord.members.set(discordId, { roles, pending: false });
  await insertLink(
    {
      discord_id: discordId,
      github_id: githubId,
      opened_prs: merged + 1,
      merged_prs: merged,
      apply_due_at: 0,
      ...row,
    },
    world.clock.now,
  );
}

async function link(discordId: string): Promise<LinkRow | undefined> {
  return (await allLinks()).find((row) => row.discord_id === discordId);
}

async function entries(discordId: string) {
  return parseExtraState((await link(discordId))?.extra_state);
}

async function makeDue(): Promise<void> {
  await env.DB.prepare("UPDATE links SET apply_due_at = 0").run();
}

function removeByHand(discordId: string, roleId: string): void {
  const member = world.discord.members.get(discordId);
  if (member) member.roles = member.roles.filter((role) => role !== roleId);
}

function roleCalls(method: "PUT" | "DELETE", discordId: string, roleId: string): number {
  return world.net.count(method, new RegExp(`/members/${discordId}/roles/${roleId}$`));
}

describe("extra roles beside the tiers", () => {
  it("26. gives Contributor at 5 beside the number role, and keeps it up the ladder", async () => {
    await linked("d4", 204, 4);
    await linked("d5", 205, 5);
    await linked("d10", 210, 10);
    await linked("d25", 225, 25);

    await runCron(world.env, world.deps);

    expect(world.discord.roles("d4")).toEqual(["role-merged"]);
    expect(world.discord.roles("d5")).toEqual(["role-contributor", "role-merged-5"]);
    expect(world.discord.roles("d10")).toEqual(["role-contributor", "role-merged-10"]);
    expect(world.discord.roles("d25")).toEqual(["role-contributor", "role-merged-25"]);
    expect(await entries("d5")).toEqual([{ role_id: ROLE, by: "bot", at: world.clock.now, off: false }]);
    expect(await entries("d4")).toEqual([]);

    await env.DB.prepare("UPDATE links SET merged_prs = 10, opened_prs = 11 WHERE discord_id = 'd5'").run();
    await makeDue();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d5")).toEqual(["role-contributor", "role-merged-10"]);
    expect(roleCalls("DELETE", "d5", ROLE)).toBe(0);
  });

  it("27. leaves a hand-given Contributor alone for a member with 2 merged, through unlinking", async () => {
    await linked("d1", 301, 2, [ROLE]);

    await runCron(world.env, world.deps);
    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged"]);
    expect(await entries("d1")).toEqual([]);

    await unlinkThroughWeb(world, "d1");

    expect(world.discord.roles("d1")).toEqual(["role-contributor"]);
    expect(roleCalls("DELETE", "d1", ROLE)).toBe(0);
  });

  it("28. records a hand-given Contributor as such for a member with 7 merged, and leaves it on unlink", async () => {
    await linked("d1", 302, 7, [ROLE]);

    await runCron(world.env, world.deps);
    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-5"]);
    expect(await entries("d1")).toEqual([{ role_id: ROLE, by: "hand", at: world.clock.now, off: false }]);
    expect(roleCalls("PUT", "d1", ROLE)).toBe(0);

    await unlinkThroughWeb(world, "d1");

    expect(world.discord.roles("d1")).toEqual(["role-contributor"]);
  });

  it("29. takes a bot-given Contributor and the number role off when the member unlinks", async () => {
    await linked("d1", 303, 7);
    await runCron(world.env, world.deps);
    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-5"]);

    await unlinkThroughWeb(world, "d1");

    expect(world.discord.roles("d1")).toEqual([]);
    expect(await allLinks()).toEqual([]);
  });

  it("30. takes the old account's bot-given Contributor off before a move, and refuses the move if Discord won't", async () => {
    world.github.users.set(304, { login: "mover", opened: 8, merged: 7 });
    world.discord.members.set("dA", { roles: [], pending: false });
    world.discord.members.set("dB", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 304 });
    expect(world.discord.roles("dA")).toEqual(["role-contributor", "role-merged-5"]);

    world.discord.refusedRoles.add(ROLE);
    const refused = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dB", githubUserId: 304 });

    expect(refused.response.status).toBe(500);
    expect((await allLinks()).map((row) => row.discord_id)).toEqual(["dA"]);
    expect(world.discord.roles("dB")).toEqual([]);

    world.discord.refusedRoles.clear();
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dB", githubUserId: 304 });

    expect(world.discord.roles("dA")).toEqual([]);
    expect(world.discord.roles("dB")).toEqual(["role-contributor", "role-merged-5"]);
    expect((await allLinks()).map((row) => row.discord_id)).toEqual(["dB"]);
  });

  it("gives the old account back what a refused move already took off, and makes its link due", async () => {
    world.github.users.set(320, { login: "mover", opened: 8, merged: 7 });
    world.discord.members.set("dA", { roles: [], pending: false });
    world.discord.members.set("dB", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 320 });
    expect(world.discord.roles("dA")).toEqual(["role-contributor", "role-merged-5"]);

    // The move takes the tier role off, then Discord won't take Contributor off.
    world.discord.refusedRoles.add(ROLE);
    const refused = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dB", githubUserId: 320 });

    expect(refused.response.status).toBe(500);
    expect(world.discord.roles("dA")).toEqual(["role-contributor", "role-merged-5"]);
    expect(await link("dA")).toMatchObject({ github_id: 320, apply_due_at: world.clock.now });
    expect(world.discord.roles("dB")).toEqual([]);
  });

  it("has the next run give back what a refused move couldn't return, Contributor as the bot's", async () => {
    world.github.users.set(321, { login: "mover", opened: 8, merged: 7 });
    world.discord.members.set("dA", { roles: [], pending: false });
    world.discord.members.set("dB", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 321 });
    // Contributor comes off first; then Discord refuses the tier role, and
    // won't let Contributor be given back.
    const member = world.discord.members.get("dA");
    if (member) member.roles = [ROLE, "role-merged-5"];
    world.discord.refusedRoles.add("role-merged-5");
    world.discord.refusedAdds.add(ROLE);

    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dB", githubUserId: 321 });
    expect(world.discord.roles("dA")).toEqual(["role-merged-5"]);

    world.discord.refusedRoles.clear();
    world.discord.refusedAdds.clear();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("dA")).toEqual(["role-contributor", "role-merged-5"]);
    expect(await entries("dA")).toEqual([{ role_id: ROLE, by: "bot", at: world.clock.now, off: false }]);
  });

  it("forgets a removal by a person the cron hasn't seen yet when the account links another GitHub account", async () => {
    world.github.users.set(322, { login: "first", opened: 8, merged: 7 });
    world.github.users.set(323, { login: "second", opened: 8, merged: 7 });
    world.discord.members.set("d1", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d1", githubUserId: 322 });
    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-5"]);

    removeByHand("d1", ROLE);
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d1", githubUserId: 323 });

    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-5"]);
    expect(await entries("d1")).toEqual([{ role_id: ROLE, by: "bot", at: world.clock.now, off: false }]);
  });

  it("31. a Discord account that links a GitHub account with no merged PRs loses only a bot-given Contributor", async () => {
    world.github.users.set(305, { login: "first", opened: 8, merged: 7 });
    world.github.users.set(306, { login: "second", opened: 1, merged: 0 });
    world.github.users.set(307, { login: "third", opened: 8, merged: 7 });
    world.github.users.set(308, { login: "fourth", opened: 1, merged: 0 });
    world.discord.members.set("dBot", { roles: [], pending: false });
    world.discord.members.set("dHand", { roles: [ROLE], pending: false });

    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dBot", githubUserId: 305 });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dHand", githubUserId: 307 });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dBot", githubUserId: 306 });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dHand", githubUserId: 308 });

    expect(world.discord.roles("dBot")).toEqual(["role-opened"]);
    expect(world.discord.roles("dHand")).toEqual(["role-contributor", "role-opened"]);
    expect(await entries("dBot")).toEqual([]);
    expect(await entries("dHand")).toEqual([]);
  });

  it("32. leaves a bot-given Contributor off once a person takes it off, and doesn't touch it on unlink", async () => {
    await linked("d1", 309, 7);
    await runCron(world.env, world.deps);
    removeByHand("d1", ROLE);
    world.clock.advance(HOUR);

    await makeDue();
    await runCron(world.env, world.deps);
    await makeDue();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);
    expect(roleCalls("PUT", "d1", ROLE)).toBe(1);
    expect(await entries("d1")).toEqual([expect.objectContaining({ role_id: ROLE, by: "bot", off: true })]);

    world.discord.members.get("d1")?.roles.push(ROLE);
    await unlinkThroughWeb(world, "d1");

    expect(roleCalls("DELETE", "d1", ROLE)).toBe(0);
    expect(world.discord.roles("d1")).toEqual(["role-contributor"]);
  });

  it("33. leaves a hand-given Contributor off once a person takes it off", async () => {
    await linked("d1", 310, 7, [ROLE]);
    await runCron(world.env, world.deps);
    removeByHand("d1", ROLE);
    world.clock.advance(HOUR);

    await makeDue();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);
    expect(roleCalls("PUT", "d1", ROLE)).toBe(0);
    expect(await entries("d1")).toEqual([expect.objectContaining({ role_id: ROLE, by: "hand", off: true })]);
  });

  it("34. gives Contributor back to a member who left and rejoined", async () => {
    await linked("d1", 311, 7);
    await runCron(world.env, world.deps);
    world.clock.advance(HOUR);
    world.discord.members.set("d1", { roles: [], pending: false, joinedAt: world.clock.now });
    world.clock.advance(MINUTE);

    await makeDue();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-5"]);
    expect(await entries("d1")).toEqual([{ role_id: ROLE, by: "bot", at: world.clock.now, off: false }]);
  });

  it("35. a deleted Contributor row takes back bot-given copies only, and leaves the number roles", async () => {
    await linked("dBot", 312, 7);
    await linked("dHand", 313, 7, [ROLE]);
    await runCron(world.env, world.deps);

    await env.DB.prepare("DELETE FROM extra_roles WHERE role_id = ?").bind(ROLE).run();
    expect((await link("dBot"))?.apply_due_at).toBe(0);
    await runCron(world.env, world.deps);

    expect(world.discord.roles("dBot")).toEqual(["role-merged-5"]);
    expect(world.discord.roles("dHand")).toEqual(["role-contributor", "role-merged-5"]);
    expect(await entries("dBot")).toEqual([]);
    expect(await entries("dHand")).toEqual([]);
  });

  it("36. raising the threshold to 10 takes back bot-given copies under 10 only", async () => {
    await linked("d7", 314, 7);
    await linked("d12", 315, 12);
    await linked("dHand", 316, 7, [ROLE]);
    await runCron(world.env, world.deps);

    await env.DB.prepare("UPDATE extra_roles SET min_merged = 10 WHERE role_id = ?").bind(ROLE).run();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d7")).toEqual(["role-merged-5"]);
    expect(world.discord.roles("d12")).toEqual(["role-contributor", "role-merged-10"]);
    expect(world.discord.roles("dHand")).toEqual(["role-contributor", "role-merged-5"]);
  });

  it("37. sets the number role when Discord refuses the extra role, and doesn't retry every five minutes", async () => {
    world.discord.refusedRoles.add(ROLE);
    await linked("d1", 317, 7);

    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);
    expect((await link("d1"))?.apply_due_at).toBeNull();
    expect(await entries("d1")).toEqual([]);

    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);
    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);

    expect(roleCalls("PUT", "d1", ROLE)).toBe(1);
  });

  it("gives back a role a person took off once the member leaves and rejoins, then keeps a later removal", async () => {
    await linked("d1", 324, 7);
    await runCron(world.env, world.deps);
    removeByHand("d1", ROLE);
    world.clock.advance(HOUR);
    await makeDue();
    await runCron(world.env, world.deps);
    expect(await entries("d1")).toEqual([expect.objectContaining({ off: true })]);

    world.clock.advance(HOUR);
    world.discord.members.set("d1", { roles: [], pending: false, joinedAt: world.clock.now });
    world.clock.advance(MINUTE);
    await makeDue();
    await runCron(world.env, world.deps);
    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-5"]);

    removeByHand("d1", ROLE);
    world.clock.advance(HOUR);
    await makeDue();
    await runCron(world.env, world.deps);
    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);
    expect(await entries("d1")).toEqual([expect.objectContaining({ off: true })]);
  });

  it("tries a refused extra role again at the member's next daily recheck", async () => {
    world.discord.refusedRoles.add(ROLE);
    await linked("d1", 319, 7);
    await runCron(world.env, world.deps);
    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);

    world.discord.refusedRoles.clear();
    world.clock.advance(DAY + MINUTE);
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-5"]);
  });

  it("sets the extra role when Discord refuses the tier role, and doesn't retry it every five minutes", async () => {
    world.discord.refusedRoles.add("role-merged-5");
    await linked("d1", 320, 7);

    await runCron(world.env, world.deps);
    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-contributor"]);
    expect((await link("d1"))?.apply_due_at).toBeNull();
    expect(roleCalls("PUT", "d1", "role-merged-5")).toBe(1);
  });

  it("keeps a removal by a person when the role stops being earned and is earned again", async () => {
    await linked("d1", 321, 7);
    await runCron(world.env, world.deps);
    removeByHand("d1", ROLE);
    world.clock.advance(HOUR);
    await makeDue();
    await runCron(world.env, world.deps);

    await env.DB.prepare("UPDATE extra_roles SET min_merged = 10 WHERE role_id = ?").bind(ROLE).run();
    await runCron(world.env, world.deps);
    await env.DB.prepare("UPDATE extra_roles SET min_merged = 5 WHERE role_id = ?").bind(ROLE).run();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);
    expect(roleCalls("PUT", "d1", ROLE)).toBe(1);
  });

  it("forgets a removal by a person when the Discord account links a different GitHub account", async () => {
    world.github.users.set(322, { login: "first", opened: 8, merged: 7 });
    world.github.users.set(323, { login: "second", opened: 9, merged: 8 });
    world.discord.members.set("dA", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 322 });
    removeByHand("dA", ROLE);
    world.clock.advance(HOUR);
    await makeDue();
    await runCron(world.env, world.deps);
    expect(await entries("dA")).toEqual([expect.objectContaining({ off: true })]);

    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 322 });
    expect(world.discord.roles("dA")).toEqual(["role-merged-5"]);

    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 323 });
    expect(world.discord.roles("dA")).toEqual(["role-contributor", "role-merged-5"]);
    expect(await entries("dA")).toEqual([{ role_id: ROLE, by: "bot", at: world.clock.now, off: false }]);
  });

  it("keeps a grant recorded between the relink's read of the roles and its save", async () => {
    world.github.users.set(326, { login: "first", opened: 8, merged: 7 });
    world.github.users.set(327, { login: "second", opened: 2, merged: 1 });
    world.discord.members.set("dA", { roles: [], pending: false });
    await linked("dA", 326, 7, ["role-merged-5"], { apply_due_at: null, applied_role_id: "role-merged-5" });
    const grantedAt = world.clock.now;
    // A cron apply for the old link gives Contributor and records it just after
    // the relink has read the member's roles.
    world.discord.afterMemberRead = async (userId) => {
      world.discord.members.get(userId)?.roles.push(ROLE);
      await recordGivenExtra(world.env, userId, { role_id: ROLE, by: "bot", at: grantedAt, off: false });
    };

    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 327 });

    // The new account doesn't earn Contributor, and the bot gave this copy, so it comes off.
    expect(world.discord.roles("dA")).toEqual(["role-merged"]);
    expect(await entries("dA")).toEqual([]);
  });

  it("still forgets a removal by a person on a relink when the member's roles can't be read", async () => {
    world.github.users.set(324, { login: "first", opened: 8, merged: 7 });
    world.github.users.set(325, { login: "second", opened: 9, merged: 8 });
    world.discord.members.set("dA", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 324 });
    removeByHand("dA", ROLE);
    world.clock.advance(HOUR);
    await makeDue();
    await runCron(world.env, world.deps);
    expect(await entries("dA")).toEqual([expect.objectContaining({ off: true })]);

    world.discord.memberReadFailure = 503;
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 325 });

    expect(await entries("dA")).toEqual([]);
  });

  it("keeps who gave an extra role when a later one fails part way, and takes both off on unlink", async () => {
    await env.DB.prepare(
      "INSERT INTO extra_roles (role_id, name, min_opened, min_merged) VALUES ('role-veteran', 'Veteran', 1, 20)",
    ).run();
    await linked("d1", 330, 25);
    let failing = true;
    world.net.on("PUT", /\/members\/d1\/roles\/role-veteran$/, () => {
      if (failing) return Response.json({ message: "Internal Server Error" }, { status: 500 });
      world.discord.members.get("d1")?.roles.push("role-veteran");
      return new Response(null, { status: 204 });
    });

    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-25"]);
    expect(await entries("d1")).toEqual([{ role_id: ROLE, by: "bot", at: world.clock.now, off: false }]);
    expect((await link("d1"))?.apply_due_at).toBe(world.clock.now + 4 * MINUTE);

    failing = false;
    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-25", "role-veteran"]);
    expect((await entries("d1")).map((entry) => [entry.role_id, entry.by])).toEqual([
      [ROLE, "bot"],
      ["role-veteran", "bot"],
    ]);

    await unlinkThroughWeb(world, "d1");

    expect(world.discord.roles("d1")).toEqual([]);
  });

  it("keeps who gave an extra role when the member relinks to another account during the change", async () => {
    world.github.users.set(332, { login: "user332", opened: 0, merged: 0 });
    await linked("dA", 331, 7);
    let relinked = false;
    world.net.on("PUT", /\/members\/dA\/roles\/role-contributor$/, async () => {
      // The relink finishes while Discord is adding the role the old account earned.
      if (!relinked) {
        relinked = true;
        await saveLink(world.env, {
          discordId: "dA",
          githubId: 332,
          githubLogin: "user332",
          opened: 0,
          merged: 0,
          now: world.clock.now,
          dirty: false,
        });
      }
      world.discord.members.get("dA")?.roles.push(ROLE);
      return new Response(null, { status: 204 });
    });

    await runCron(world.env, world.deps);

    expect(world.discord.roles("dA")).toEqual(["role-contributor", "role-merged-5"]);
    expect(await link("dA")).toMatchObject({ github_id: 332, applied_role_id: null, apply_due_at: world.clock.now });
    expect(await entries("dA")).toEqual([{ role_id: ROLE, by: "bot", at: world.clock.now, off: false }]);

    await runCron(world.env, world.deps);

    expect(world.discord.roles("dA")).toEqual([]);
    expect(await entries("dA")).toEqual([]);
  });

  it("doesn't overwrite a grant another apply recorded after this one read the link, and makes the link due", async () => {
    const granted = { role_id: ROLE, by: "bot", at: world.clock.now - HOUR, off: false };
    await linked("d1", 330, 7, [ROLE, "role-merged-5"], {
      applied_role_id: "role-merged-5",
      extra_state: JSON.stringify([granted]),
    });
    const stored = await link("d1");
    if (!stored) throw new Error("no link");
    // This apply read the link before the other recorded its grant.
    const stale: LinkRow = { ...stored, extra_state: "[]" };

    await applyTier(world.env, world.deps, stale, await getTiers(world.env), await getExtraRoles(world.env));

    expect(await entries("d1")).toEqual([granted]);
    expect((await link("d1"))?.apply_due_at).toBe(world.clock.now);
    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-5"]);
  });

  it("refuses its final save when another apply's grant landed before this one's own grant was recorded", async () => {
    await env.DB.prepare(
      "INSERT INTO extra_roles (role_id, name, min_opened, min_merged) VALUES ('role-second', 'Second', 1, 5)",
    ).run();
    const other = { role_id: "role-second", by: "bot", at: world.clock.now - HOUR, off: false };
    await linked("d1", 331, 7, ["role-second", "role-merged-5"], {
      applied_role_id: "role-merged-5",
      extra_state: JSON.stringify([other]),
    });
    const stored = await link("d1");
    if (!stored) throw new Error("no link");
    // This apply read the link before the other apply recorded its grant.
    const stale: LinkRow = { ...stored, extra_state: "[]" };

    await applyTier(world.env, world.deps, stale, await getTiers(world.env), await getExtraRoles(world.env));

    const now = world.clock.now;
    expect((await entries("d1")).sort((a, b) => a.role_id.localeCompare(b.role_id))).toEqual([
      { role_id: ROLE, by: "bot", at: now, off: false },
      other,
    ]);
    expect((await link("d1"))?.apply_due_at).toBe(now);
  });

  it("38. gives a second extra role added as a row, with no code change", async () => {
    await linked("d1", 318, 25);
    await runCron(world.env, world.deps);

    await env.DB.prepare(
      "INSERT INTO extra_roles (role_id, name, min_opened, min_merged) VALUES ('role-veteran', 'Veteran', 1, 20)",
    ).run();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-25", "role-veteran"]);
  });

  it("39. refuses a role that is both a tier and an extra role, and an extra role earned without a merge", async () => {
    await expect(
      env.DB.prepare(
        "INSERT INTO extra_roles (role_id, name, min_opened, min_merged) VALUES ('role-merged-5', 'Twice', 1, 5)",
      ).run(),
    ).rejects.toThrow(/already a tier/);
    await expect(
      env.DB.prepare(
        "INSERT INTO tiers (role_id, name, min_opened, min_merged) VALUES ('role-contributor', 'Twice', 1, 7)",
      ).run(),
    ).rejects.toThrow(/already an extra role/);
    await expect(
      env.DB.prepare(
        "INSERT INTO extra_roles (role_id, name, min_opened, min_merged) VALUES ('role-opener', 'Opener', 1, 0)",
      ).run(),
    ).rejects.toThrow(/CHECK/);
  });

  it("40. /stats counts the copies the bot gave and nobody took off, with no account ids", async () => {
    await linked("dBot1", 401, 7);
    await linked("dBot2", 402, 9);
    await linked("dHand", 403, 7, [ROLE]);
    await linked("dOff", 404, 8);
    await runCron(world.env, world.deps);
    removeByHand("dOff", ROLE);
    world.clock.advance(HOUR);
    await makeDue();
    await runCron(world.env, world.deps);

    const response = await handleRequest(
      new Request(`${ORIGIN}/stats`, { headers: { Authorization: "Bearer stats-token" } }),
      world.env,
      world.deps,
    );
    const text = await response.text();

    expect(JSON.parse(text).extra_roles_given).toEqual([{ role_id: ROLE, name: "Contributor", given: 2 }]);
    for (const id of ["dBot1", "dBot2", "dHand", "dOff", "401", "402", "403", "404"]) expect(text).not.toContain(id);
  });

  it("/stats counts each deleted extra role's copies apart", async () => {
    const given = (roleId: string) => JSON.stringify([{ role_id: roleId, by: "bot", at: 1, off: false }]);
    await insertLink({ discord_id: "dA", github_id: 406, extra_state: given("role-gone-a") }, world.clock.now);
    await insertLink({ discord_id: "dB", github_id: 407, extra_state: given("role-gone-b") }, world.clock.now);

    const response = await handleRequest(
      new Request(`${ORIGIN}/stats`, { headers: { Authorization: "Bearer stats-token" } }),
      world.env,
      world.deps,
    );

    const counted = JSON.parse(await response.text()).extra_roles_given as { role_id: string; given: number }[];
    expect(counted.map((row) => [row.role_id, row.given]).sort()).toEqual([
      ["role-gone-a", 1],
      ["role-gone-b", 1],
    ]);
  });

  it("keeps the role held after a rejoin as seen, so a later removal by a person sticks", async () => {
    await linked("d1", 408, 7);
    await runCron(world.env, world.deps);
    world.clock.advance(HOUR);
    // The member leaves and rejoins, and a moderator gives the role back before the next check.
    world.discord.members.set("d1", { roles: ["role-merged-5", ROLE], pending: false, joinedAt: world.clock.now });
    world.clock.advance(MINUTE);
    await makeDue();
    await runCron(world.env, world.deps);
    expect(await entries("d1")).toEqual([{ role_id: ROLE, by: "bot", at: world.clock.now, off: false }]);

    removeByHand("d1", ROLE);
    world.clock.advance(HOUR);
    await makeDue();
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-merged-5"]);
    expect(await entries("d1")).toEqual([expect.objectContaining({ off: true })]);
    expect(roleCalls("PUT", "d1", ROLE)).toBe(1);
  });

  it("doesn't take off a role that moved from the extra roles to the tiers", async () => {
    await linked("d1", 409, 7);
    await runCron(world.env, world.deps);
    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged-5"]);

    await env.DB.batch([
      env.DB.prepare("DELETE FROM extra_roles WHERE role_id = ?").bind(ROLE),
      env.DB.prepare("INSERT INTO tiers (role_id, name, min_opened, min_merged) VALUES (?, 'Contributor', 1, 6)").bind(ROLE),
    ]);
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-contributor"]);
    expect(roleCalls("DELETE", "d1", ROLE)).toBe(0);
    expect((await link("d1"))?.applied_role_id).toBe(ROLE);
    expect(await entries("d1")).toEqual([]);
  });

  it("doesn't take off a role that moved from the tiers to the extra roles", async () => {
    await linked("d1", 405, 7, ["role-merged-5"], { applied_role_id: "role-merged-5" });
    await env.DB.batch([
      env.DB.prepare("DELETE FROM tiers WHERE role_id = 'role-merged-5'"),
      env.DB.prepare(
        "INSERT INTO extra_roles (role_id, name, min_opened, min_merged) VALUES ('role-merged-5', 'Five', 1, 5)",
      ),
    ]);

    await runCron(world.env, world.deps);

    expect(world.discord.roles("d1")).toEqual(["role-contributor", "role-merged", "role-merged-5"]);
    expect(roleCalls("DELETE", "d1", "role-merged-5")).toBe(0);
  });

  it("shows Contributor on the result page when the bot gives it while linking, and not when they had it", async () => {
    world.github.users.set(501, { login: "fresh", opened: 6, merged: 5 });
    world.github.users.set(502, { login: "known", opened: 6, merged: 5 });
    world.discord.members.set("dNew", { roles: [], pending: false });
    world.discord.members.set("dOld", { roles: [ROLE], pending: false });

    const given = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dNew", githubUserId: 501 });
    const held = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dOld", githubUserId: 502 });

    const line = "Your <strong>Contributor</strong> role is on your account. It stays as you move up.";
    expect(given.html).toContain(line);
    expect(held.html).not.toContain(line);
    expect(given.html).toContain("Your <strong>5 Merged PRs</strong> role is already on your account");
  });
});
