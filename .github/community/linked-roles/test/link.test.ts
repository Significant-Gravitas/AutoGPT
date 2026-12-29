import { env } from "cloudflare:workers";
import { beforeEach, describe, expect, it } from "vitest";
import { DAY, HOUR, MINUTE } from "../src/env";
import { PRIVACY_LINE } from "../src/pages";
import { runCron } from "../src/sync";
import {
  allLinks,
  BADGE_ROLE,
  cookieFrom,
  get,
  insertLink,
  linkThroughWeb,
  makeWorld,
  resetDb,
  seedTiers,
  unlinkThroughWeb,
  type World,
} from "./helpers";

let world: World;

beforeEach(async () => {
  await resetDb();
  await seedTiers();
  world = await makeWorld();
});

async function joinEvents(): Promise<unknown[]> {
  const { results } = await env.DB.prepare("SELECT entry, outcome FROM join_events ORDER BY rowid").all();
  return results;
}

async function databaseDump(): Promise<string> {
  const tables = ["links", "tiers", "app_tokens", "join_events"];
  const dumps = await Promise.all(tables.map((table) => env.DB.prepare(`SELECT * FROM ${table}`).all()));
  return JSON.stringify(dumps.map((dump) => dump.results));
}

function allTokensRevoked(world: World): boolean {
  const tokens = [...world.discord.accessTokens.keys()];
  return tokens.length > 0 && tokens.every((token) => world.discord.revoked.has(token));
}

// The Discord leg only: returns the cookie and GitHub URL the member would
// carry to GitHub.
async function signInToDiscord(world: World, discordUserId: string, path = "/link") {
  const start = await get(world, path);
  const discordUrl = new URL(start.headers.get("Location") ?? "");
  const code = world.discord.issueCode(discordUserId, (discordUrl.searchParams.get("scope") ?? "").split(" "));
  const fromDiscord = await get(
    world,
    `/discord/callback?code=${code}&state=${discordUrl.searchParams.get("state")}`,
    cookieFrom(start),
  );
  return { cookie: cookieFrom(fromDiscord), githubUrl: new URL(fromDiscord.headers.get("Location") ?? "") };
}

describe("linking", () => {
  it("gives a member with 2 opened and 0 merged PRs only the PR Opened role", async () => {
    world.github.users.set(101, { login: "octo", opened: 2, merged: 0 });
    world.discord.members.set("d1", { roles: ["unrelated"], pending: false });

    const { response, html } = await linkThroughWeb(world, {
      entry: "linked_role",
      discordUserId: "d1",
      githubUserId: 101,
    });

    expect(response.status).toBe(200);
    expect(world.discord.roles("d1")).toEqual(["role-opened", "unrelated"]);
    expect(html).toContain("Your <strong>PR Opened</strong> role is already on your account");
    expect(html).toContain("2 opened, 0 merged");
    expect(html).toContain("Go back to Discord and press Finish");
    expect(html).toContain(PRIVACY_LINE);
    expect(html).toContain('<a href="/privacy">roles.test/privacy</a>');
    expect(await allLinks()).toEqual([
      expect.objectContaining({
        discord_id: "d1",
        github_id: 101,
        github_login: "octo",
        opened_prs: 2,
        merged_prs: 0,
        applied_role_id: "role-opened",
        apply_due_at: null,
        dirty_since: null,
      }),
    ]);
  });

  it("says Discord didn't save the badge, and offers to link again, when the badge write fails", async () => {
    world.github.users.set(140, { login: "nobadge", opened: 2, merged: 0 });
    world.discord.members.set("d40", { roles: [], pending: false });
    world.discord.connectionFailure = 503;

    const { html } = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d40", githubUserId: 140 });

    expect(html).toContain(`Discord didn't save your GitHub Linked badge. <a href="/linked-role">Link again</a>`);
    expect(html).not.toContain("press Finish");
    expect(await allLinks()).toEqual([expect.objectContaining({ discord_id: "d40", github_id: 140 })]);
  });

  it("doesn't confirm a tier role Discord refused", async () => {
    world.github.users.set(141, { login: "blocked", opened: 2, merged: 0 });
    world.discord.members.set("d41", { roles: [], pending: false });
    world.discord.refusedRoles.add("role-opened");

    const { html } = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d41", githubUserId: 141 });

    expect(html).toContain("Discord didn't let us give you the <strong>PR Opened</strong> role just now.");
    expect(html).not.toContain("is already on your account");
  });

  it("writes the badge, with the GitHub login, and no tier role for a member with no PRs", async () => {
    world.github.users.set(102, { login: "newcomer", opened: 0, merged: 0 });
    world.discord.members.set("d2", { roles: [], pending: false });

    const { html } = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d2", githubUserId: 102 });

    expect(world.discord.roles("d2")).toEqual([]);
    expect(world.discord.connections).toEqual([
      {
        userId: "d2",
        body: { platform_name: "GitHub", platform_username: "newcomer", metadata: { github_linked: "1" } },
      },
    ]);
    expect(html).toContain("Your first tier role arrives when you open a pull request.");
  });

  it("asks Discord to join servers only from /link", async () => {
    const scope = async (path: string) =>
      new URL((await get(world, path)).headers.get("Location") ?? "").searchParams.get("scope");
    expect(await scope("/link")).toBe("identify role_connections.write guilds.join");
    expect(await scope("/linked-role")).toBe("identify role_connections.write");
    expect(await scope("/unlink")).toBe("identify role_connections.write");
  });

  it("sends Discord and GitHub the fixed redirect URLs, and GitHub a PKCE challenge", async () => {
    const start = await get(world, "/link");
    const discordUrl = new URL(start.headers.get("Location") ?? "");
    expect(discordUrl.origin + discordUrl.pathname).toBe("https://discord.com/oauth2/authorize");
    expect(discordUrl.searchParams.get("redirect_uri")).toBe("https://roles.test/discord/callback");
    expect(start.headers.get("Set-Cookie")).toMatch(/HttpOnly; Secure; SameSite=Lax; Max-Age=600/);

    world.discord.members.set("d3", { roles: [], pending: false });
    const { githubUrl } = await signInToDiscord(world, "d3");
    expect(githubUrl.origin + githubUrl.pathname).toBe("https://github.com/login/oauth/authorize");
    expect(githubUrl.searchParams.get("redirect_uri")).toBe("https://roles.test/github/callback");
    expect(githubUrl.searchParams.get("code_challenge_method")).toBe("S256");
    expect(githubUrl.searchParams.get("code_challenge")).toMatch(/^[A-Za-z0-9_-]{43}$/);
  });

  it.each([
    ["joined", false, "you've joined the AutoGPT Discord"],
    ["already_member", true, "You're linked as <strong>joiner</strong>.</p>"],
  ])("records %s from the join and still writes the badge and the role", async (outcome, member, text) => {
    world.github.users.set(103, { login: "joiner", opened: 3, merged: 1 });
    if (member) world.discord.members.set("d4", { roles: [], pending: false });

    const { html } = await linkThroughWeb(world, { entry: "link", discordUserId: "d4", githubUserId: 103 });

    expect(await joinEvents()).toEqual([{ entry: "link", outcome }]);
    expect(world.discord.roles("d4")).toEqual(["role-merged"]);
    expect(world.discord.connections).toHaveLength(1);
    expect(html).toContain(text);
    expect(html).toContain("press Finish");
  });

  it("records a link from inside Discord without trying to join", async () => {
    world.github.users.set(104, { login: "insider", opened: 1, merged: 0 });
    world.discord.members.set("d5", { roles: [], pending: false });

    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d5", githubUserId: 104 });

    expect(await joinEvents()).toEqual([{ entry: "linked_role", outcome: "not_attempted" }]);
    expect(world.net.count("PUT", /\/guilds\/guild-1\/members\/d5$/)).toBe(0);
  });

  it("refuses a banned account: no link, no badge, token revoked", async () => {
    world.github.users.set(105, { login: "banned", opened: 9, merged: 9 });
    world.discord.banned.add("d6");

    const { response, html } = await linkThroughWeb(world, { entry: "link", discordUserId: "d6", githubUserId: 105 });

    expect(response.status).toBe(403);
    expect(html).toContain("This Discord account can't join the AutoGPT server.");
    expect(await allLinks()).toEqual([]);
    expect(world.discord.connections).toEqual([]);
    expect(allTokensRevoked(world)).toBe(true);
    expect(await joinEvents()).toEqual([{ entry: "link", outcome: "banned" }]);
  });

  it.each([
    ["guild_limit", (world: World) => world.discord.atGuildLimit.add("d7"), "you've reached Discord's limit on how many servers you can join"],
    [
      "error",
      (world: World) => {
        world.discord.joinFailure = { status: 403, code: 50013 };
      },
      "we couldn't add you to the AutoGPT server",
    ],
  ])("keeps the link when the join fails with %s, and shows the invite", async (outcome, arrange, text) => {
    world.github.users.set(106, { login: "busy", opened: 1, merged: 1 });
    arrange(world);

    const { response, html } = await linkThroughWeb(world, { entry: "link", discordUserId: "d7", githubUserId: 106 });

    expect(response.status).toBe(200);
    expect(html).toContain(text);
    expect(html).toContain('<a href="https://discord.gg/invite-code">discord.gg/invite-code</a>');
    expect(html).toContain("role arrives within about ten minutes of joining");
    const [row] = await allLinks();
    expect(row?.discord_id).toBe("d7");
    expect(row?.apply_due_at).toBe(world.clock.now + 4 * MINUTE);
    expect(world.discord.connections).toHaveLength(1);
    expect(await joinEvents()).toEqual([{ entry: "link", outcome }]);
  });

  it("links someone who isn't in the server and gives the role once they join", async () => {
    world.github.users.set(107, { login: "outside", opened: 1, merged: 0 });

    const { response, html } = await linkThroughWeb(world, {
      entry: "linked_role",
      discordUserId: "d8",
      githubUserId: 107,
    });
    expect(response.status).toBe(200);
    expect(html).toContain("role arrives within about ten minutes of joining the server with");
    expect(html).toContain("If you wait more than an hour, it can take up to a day.");

    world.discord.members.set("d8", { roles: [], pending: false });
    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);

    expect(world.discord.roles("d8")).toEqual(["role-opened"]);
    expect((await allLinks())[0]?.apply_due_at).toBeNull();
  });

  it("gives a member who rejoins through /link their role in the same request, and stops waiting", async () => {
    const now = world.clock.now;
    world.github.users.set(115, { login: "returner", opened: 3, merged: 1 });
    await insertLink(
      {
        discord_id: "d12",
        github_id: 115,
        github_login: "returner",
        opened_prs: 3,
        merged_prs: 1,
        applied_role_id: "role-merged",
        linked_at: now - 30 * DAY,
        synced_at: now - 3 * DAY,
        waiting_since: now - 3 * DAY,
        apply_due_at: now + 12 * HOUR,
      },
      now,
    );

    const { html } = await linkThroughWeb(world, { entry: "link", discordUserId: "d12", githubUserId: 115 });

    expect(html).toContain("you've joined the AutoGPT Discord");
    expect(world.discord.roles("d12")).toEqual(["role-merged"]);
    expect(await allLinks()).toEqual([
      expect.objectContaining({ discord_id: "d12", waiting_since: null, apply_due_at: null }),
    ]);
  });

  it("stops waiting on a new sign-in even when Discord fails the role write, and retries soon", async () => {
    const now = world.clock.now;
    world.github.users.set(116, { login: "retrier", opened: 3, merged: 1 });
    await insertLink(
      {
        discord_id: "d13",
        github_id: 116,
        github_login: "retrier",
        opened_prs: 3,
        merged_prs: 1,
        applied_role_id: "role-merged",
        linked_at: now - 30 * DAY,
        synced_at: now - 3 * DAY,
        waiting_since: now - 3 * DAY,
        apply_due_at: now + 12 * HOUR,
      },
      now,
    );
    world.discord.roleChangeFailure = { status: 500, code: 0 };

    await linkThroughWeb(world, { entry: "link", discordUserId: "d13", githubUserId: 116 });

    expect(await allLinks()).toEqual([
      expect.objectContaining({ discord_id: "d13", waiting_since: null, apply_due_at: now + 4 * MINUTE }),
    ]);
  });

  it("gives no role to someone who hasn't accepted the rules yet", async () => {
    world.github.users.set(108, { login: "screened", opened: 2, merged: 2 });
    world.discord.members.set("d9", { roles: [], pending: true });

    const { html } = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d9", githubUserId: 108 });

    expect(world.discord.roles("d9")).toEqual([]);
    expect(html).toContain("arrives within about ten minutes of accepting the server rules in Discord");
    expect((await allLinks())[0]?.apply_due_at).not.toBeNull();
  });

  it("still links when GitHub can't be searched, and the cron counts later", async () => {
    world.github.users.set(109, { login: "unlucky", opened: 2, merged: 1 });
    world.discord.members.set("d10", { roles: [], pending: false });
    world.github.searchFailure = 503;

    const { response, html } = await linkThroughWeb(world, {
      entry: "linked_role",
      discordUserId: "d10",
      githubUserId: 109,
    });
    expect(response.status).toBe(200);
    expect(html).toContain("We couldn't count your pull requests just now.");
    expect((await allLinks())[0]?.dirty_since).toBe(world.clock.now);
    expect(world.discord.roles("d10")).toEqual([]);

    world.github.searchFailure = null;
    world.clock.advance(5 * MINUTE);
    await runCron(world.env, world.deps);
    expect(world.discord.roles("d10")).toEqual(["role-merged"]);
  });

  it("moves a GitHub account to the Discord account that links it last", async () => {
    world.github.users.set(110, { login: "mover", opened: 6, merged: 5 });
    world.discord.members.set("dA", { roles: [], pending: false });
    world.discord.members.set("dB", { roles: [], pending: false });

    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 110 });
    expect(world.discord.roles("dA")).toEqual(["role-merged-5"]);
    world.discord.members.get("dA")?.roles.push(BADGE_ROLE);

    const { response } = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dB", githubUserId: 110 });

    expect(response.status).toBe(200);
    expect(world.discord.roles("dA")).toEqual([]);
    expect(world.discord.roles("dB")).toEqual(["role-merged-5"]);
    expect((await allLinks()).map((row) => row.discord_id)).toEqual(["dB"]);
  });

  it("finishes a move when Discord refuses to remove the old account's badge", async () => {
    world.github.users.set(111, { login: "mover", opened: 2, merged: 1 });
    world.discord.members.set("dA", { roles: [], pending: false });
    world.discord.members.set("dB", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 111 });
    world.discord.members.get("dA")?.roles.push(BADGE_ROLE);
    world.discord.refuseBadgeRemoval = true;

    const { response } = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dB", githubUserId: 111 });

    expect(response.status).toBe(200);
    expect(world.discord.roles("dA")).toEqual([BADGE_ROLE]);
    expect(world.discord.roles("dB")).toEqual(["role-merged"]);
    expect((await allLinks()).map((row) => row.discord_id)).toEqual(["dB"]);
  });

  it("keeps the link where it is when the old account's tier role can't be taken off", async () => {
    world.github.users.set(114, { login: "mover", opened: 6, merged: 5 });
    world.discord.members.set("dA", { roles: [], pending: false });
    world.discord.members.set("dB", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dA", githubUserId: 114 });
    world.discord.roleChangeFailure = { status: 500, code: 0 };

    const { response } = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dB", githubUserId: 114 });

    expect(response.status).toBe(500);
    expect(world.discord.roles("dA")).toEqual(["role-merged-5"]);
    expect(world.discord.roles("dB")).toEqual([]);
    expect((await allLinks()).map((row) => row.discord_id)).toEqual(["dA"]);

    world.discord.roleChangeFailure = null;
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "dB", githubUserId: 114 });

    expect(world.discord.roles("dA")).toEqual([]);
    expect(world.discord.roles("dB")).toEqual(["role-merged-5"]);
    expect((await allLinks()).map((row) => row.discord_id)).toEqual(["dB"]);
  });

  it("replaces a Discord account's link to a different GitHub account", async () => {
    world.github.users.set(112, { login: "first", opened: 30, merged: 30 });
    world.github.users.set(113, { login: "second", opened: 1, merged: 0 });
    world.discord.members.set("d11", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d11", githubUserId: 112 });
    expect(world.discord.roles("d11")).toEqual(["role-merged-25"]);

    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d11", githubUserId: 113 });

    expect(world.discord.roles("d11")).toEqual(["role-opened"]);
    expect(await allLinks()).toEqual([
      expect.objectContaining({ discord_id: "d11", github_id: 113, opened_prs: 1, merged_prs: 0 }),
    ]);
  });
});

describe("sign-in checks", () => {
  it("rejects a Discord callback without the session's state, before any exchange", async () => {
    const start = await get(world, "/link");
    const state = new URL(start.headers.get("Location") ?? "").searchParams.get("state");
    const code = world.discord.issueCode("d20", ["identify"]);

    for (const [path, cookie] of [
      [`/discord/callback?code=${code}`, cookieFrom(start)],
      [`/discord/callback?code=${code}&state=wrong`, cookieFrom(start)],
      [`/discord/callback?code=${code}&state=${state}`, undefined],
    ] as const) {
      const response = await get(world, path, cookie);
      expect(response.status).toBe(400);
      expect(response.headers.get("Set-Cookie")).toContain("Max-Age=0");
    }
    expect(world.net.calls).toEqual([]);
  });

  it("rejects an expired sign-in", async () => {
    const start = await get(world, "/link");
    const state = new URL(start.headers.get("Location") ?? "").searchParams.get("state");
    world.clock.advance(11 * MINUTE);

    const response = await get(world, `/discord/callback?code=x&state=${state}`, cookieFrom(start));

    expect(response.status).toBe(400);
    expect(await response.text()).toContain("A sign-in has ten minutes to finish.");
    expect(world.net.calls).toEqual([]);
  });

  it("rejects a GitHub callback without the session's state, and revokes the Discord token", async () => {
    world.discord.members.set("d21", { roles: [], pending: false });
    world.github.users.set(120, { login: "victim", opened: 1, merged: 1 });
    const { cookie, githubUrl } = await signInToDiscord(world, "d21");
    const code = world.github.issueCode(120, githubUrl.searchParams.get("code_challenge") ?? "");

    const response = await get(world, `/github/callback?code=${code}&state=wrong`, cookie);

    expect(response.status).toBe(400);
    expect(world.net.count("POST", /github\.com\/login\/oauth\/access_token/)).toBe(0);
    expect(await allLinks()).toEqual([]);
    expect(allTokensRevoked(world)).toBe(true);
  });

  it("revokes the Discord token when the member cancels at GitHub", async () => {
    const { githubUrl, cookie } = await signInToDiscord(world, "d22");

    const response = await get(
      world,
      `/github/callback?error=access_denied&state=${githubUrl.searchParams.get("state")}`,
      cookie,
    );

    expect(await response.text()).toContain("You cancelled the sign-in");
    expect(allTokensRevoked(world)).toBe(true);
    expect(await allLinks()).toEqual([]);
  });

  it("revokes the Discord token when GitHub's sign-in fails", async () => {
    const { githubUrl, cookie } = await signInToDiscord(world, "d23");

    const response = await get(
      world,
      `/github/callback?code=never-issued&state=${githubUrl.searchParams.get("state")}`,
      cookie,
    );

    expect(response.status).toBe(500);
    expect(response.headers.get("Set-Cookie")).toContain("Max-Age=0");
    expect(allTokensRevoked(world)).toBe(true);
  });

  it("revokes the GitHub token once it has read who the member is", async () => {
    world.github.users.set(140, { login: "revoked", opened: 1, merged: 0 });
    world.discord.members.set("d40", { roles: [], pending: false });

    const { response } = await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d40", githubUserId: 140 });

    expect(response.status).toBe(200);
    expect(world.github.revokedUserTokens.size).toBe(1);
  });

  it("never writes the Discord token to D1, and revokes it after linking", async () => {
    world.github.users.set(121, { login: "careful", opened: 1, merged: 0 });
    world.discord.members.set("d24", { roles: [], pending: false });

    await linkThroughWeb(world, { entry: "link", discordUserId: "d24", githubUserId: 121 });

    const dump = await databaseDump();
    for (const token of world.discord.accessTokens.keys()) expect(dump).not.toContain(token);
    expect(dump).not.toContain("github-user-token");
    expect(allTokensRevoked(world)).toBe(true);
  });

  it("can't replay a Discord callback", async () => {
    const start = await get(world, "/link");
    const discordUrl = new URL(start.headers.get("Location") ?? "");
    const code = world.discord.issueCode("d25", ["identify", "guilds.join"]);
    const path = `/discord/callback?code=${code}&state=${discordUrl.searchParams.get("state")}`;
    const first = await get(world, path, cookieFrom(start));
    expect(first.status).toBe(302);

    const replay = await get(world, path, cookieFrom(first));

    expect(replay.status).toBe(400);
  });
});

describe("unlinking", () => {
  it("clears the badge, takes off the tier roles and deletes the link", async () => {
    world.github.users.set(130, { login: "leaver", opened: 1, merged: 1 });
    world.discord.members.set("d30", { roles: ["unrelated"], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d30", githubUserId: 130 });
    world.discord.connections = [];

    const response = await unlinkThroughWeb(world, "d30");

    expect(response.status).toBe(200);
    expect(await response.text()).toContain("We removed your contributor roles and deleted your link.");
    expect(world.discord.connections).toEqual([
      { userId: "d30", body: { platform_name: "GitHub", metadata: { github_linked: "0" } } },
    ]);
    expect(world.discord.roles("d30")).toEqual(["unrelated"]);
    expect(await allLinks()).toEqual([]);
    expect(allTokensRevoked(world)).toBe(true);
  });

  it("deletes the link even when Discord won't take the tier role off, and says so", async () => {
    world.github.users.set(131, { login: "stuck", opened: 1, merged: 1 });
    world.discord.members.set("d32", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d32", githubUserId: 131 });
    world.discord.roleChangeFailure = { status: 500, code: 0 };

    const response = await unlinkThroughWeb(world, "d32");

    expect(response.status).toBe(200);
    expect(await response.text()).toContain("Discord wouldn't let us take your contributor role off");
    expect(await allLinks()).toEqual([]);
  });

  it("deletes the link but says the badge is still there when Discord won't clear it", async () => {
    world.github.users.set(132, { login: "sticky", opened: 1, merged: 1 });
    world.discord.members.set("d33", { roles: [], pending: false });
    await linkThroughWeb(world, { entry: "linked_role", discordUserId: "d33", githubUserId: 132 });
    world.discord.connectionFailure = 503;

    const html = await (await unlinkThroughWeb(world, "d33")).text();

    expect(html).toContain(`Discord didn't clear the GitHub Linked badge. <a href="/unlink">Unlink again</a>`);
    expect(html).not.toContain("leaves your profile within a minute");
    expect(await allLinks()).toEqual([]);

    const again = await (await unlinkThroughWeb(world, "d33")).text();
    expect(again).toContain("This Discord account wasn't linked. Discord didn't clear the GitHub Linked badge.");
  });

  it("clears the badge even when the account has no link", async () => {
    const response = await unlinkThroughWeb(world, "d31");

    expect(await response.text()).toContain("This Discord account wasn't linked.");
    expect(world.discord.connections).toEqual([
      { userId: "d31", body: { platform_name: "GitHub", metadata: { github_linked: "0" } } },
    ]);
    expect(allTokensRevoked(world)).toBe(true);
  });
});
