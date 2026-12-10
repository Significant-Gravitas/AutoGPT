import { env } from "cloudflare:workers";
import { beforeEach, describe, expect, it } from "vitest";
import { handleRequest } from "../src/index";
import { errorPage, escapeHtml, linkedPage, type LinkedView } from "../src/pages";
import { get, insertLink, makeWorld, ORIGIN, resetDb, seedTiers, type World } from "./helpers";

let world: World;

beforeEach(async () => {
  await resetDb();
  await seedTiers();
  world = await makeWorld();
});

function stats(token?: string): Promise<Response> {
  const headers = token === undefined ? undefined : { Authorization: `Bearer ${token}` };
  return handleRequest(new Request(`${ORIGIN}/stats`, { headers }), world.env, world.deps);
}

describe("/stats", () => {
  it("refuses a request without the right bearer token", async () => {
    expect((await stats()).status).toBe(401);
    expect((await stats("wrong")).status).toBe(401);
    expect((await stats("")).status).toBe(401);
  });

  it("refuses everything when no token is configured", async () => {
    world = await makeWorld({ STATS_TOKEN: "" });
    expect((await stats("")).status).toBe(401);
  });

  it("returns totals and no account ids", async () => {
    const now = world.clock.now;
    await insertLink(
      { discord_id: "111111", github_id: 222222, github_login: "someone", applied_role_id: "role-merged" },
      now,
    );
    await insertLink({ discord_id: "333333", github_id: 444444, github_login: "another" }, now);
    await env.DB.batch([
      env.DB.prepare("INSERT INTO join_events (at, entry, outcome) VALUES (?, 'link', 'joined')").bind(now),
      env.DB.prepare("INSERT INTO join_events (at, entry, outcome) VALUES (?, 'link', 'joined')").bind(now),
      env.DB.prepare("INSERT INTO join_events (at, entry, outcome) VALUES (?, 'link', 'already_member')").bind(now),
    ]);

    const response = await stats("stats-token");
    const text = await response.text();

    expect(response.status).toBe(200);
    expect(JSON.parse(text)).toMatchObject({
      linked_members: 2,
      members_by_role: expect.arrayContaining([
        { role_id: "role-merged", name: "PR Merged", members: 1 },
        { role_id: null, name: null, members: 1 },
      ]),
      joins_by_day: [
        { day: "2026-12-03", entry: "link", outcome: "already_member", count: 1 },
        { day: "2026-12-03", entry: "link", outcome: "joined", count: 2 },
      ],
    });
    for (const secret of ["111111", "222222", "333333", "444444", "someone", "another"]) {
      expect(text).not.toContain(secret);
    }
  });
});

describe("pages", () => {
  it("serves the privacy page with the unlink link", async () => {
    const response = await get(world, "/privacy");
    const html = await response.text();

    expect(response.status).toBe(200);
    expect(html).toContain("What we don't store: Discord or GitHub tokens");
    expect(html).toContain(
      "Your Discord sign-in is used while you link. When you finish or cancel, we ask Discord to revoke it. If that fails, or you leave partway, it stays valid until Discord expires it, within a week.",
    );
    expect(html).toContain("We count how many people join through the link, without recording who.");
    expect(html).toContain('<a href="/unlink">roles.test/unlink</a>');
    expect(response.headers.get("Content-Security-Policy")).toContain("default-src 'none'");
    expect(response.headers.get("Referrer-Policy")).toBe("no-referrer");
  });

  it("doesn't claim on the error page that nothing was linked, since an error can come after the save", async () => {
    const html = await errorPage(world.env).text();

    expect(html).toContain("Something went wrong on our side. Try again in a few minutes.");
    expect(html).not.toContain("nothing was linked");
  });

  it("serves the landing page and a 404", async () => {
    expect(await (await get(world, "/")).text()).toContain('href="/link"');
    expect((await get(world, "/nope")).status).toBe(404);
  });

  it("escapes text from outside", () => {
    expect(escapeHtml(`<img src=x onerror="alert('x')">&`)).toBe(
      "&lt;img src=x onerror=&quot;alert(&#39;x&#39;)&quot;&gt;&amp;",
    );
  });

  it("loads its fonts and logo from this origin only", async () => {
    const response = await get(world, "/");
    const html = await response.text();
    const csp = response.headers.get("Content-Security-Policy") ?? "";

    expect(csp).toContain("font-src 'self'");
    expect(csp).toContain("img-src 'self'");
    expect(html).toContain("url(/fonts/geist-latin-400-normal.woff2)");
    expect(html).toContain('<img src="/logo.png"');
    expect(html).not.toMatch(/fonts\.googleapis|fonts\.gstatic|https?:\/\/[^"'\s]+\.(woff2|png|css)/);
  });
});

describe("the result page's badge guide", () => {
  function view(overrides: Partial<LinkedView> = {}): LinkedView {
    return {
      entry: "link",
      login: "someone",
      opened: 3,
      merged: 1,
      tierName: "PR Merged",
      tierRefused: false,
      extrasGiven: [],
      badgeWritten: true,
      apply: "applied",
      join: "already_member",
      ...overrides,
    };
  }

  it("ends with the Linked Roles steps and a button into the server", async () => {
    const html = await linkedPage(world.env, view(), "c=1").text();

    expect(html).toContain("<h2>Add the GitHub Linked badge</h2>");
    expect(html).toContain(
      "Open the server, click the server name at the top left, choose Linked Roles, pick GitHub Linked and press Finish.",
    );
    expect(html).toContain(
      `<a class="button" href="https://discord.com/channels/${world.env.DISCORD_GUILD_ID}">Open the AutoGPT server</a>`,
    );
    expect(html.indexOf("Add the GitHub Linked badge")).toBeGreaterThan(html.indexOf("is already on your account"));
  });

  it("sends someone who isn't in the server to the invite instead", async () => {
    const html = await linkedPage(world.env, view({ join: "guild_limit", apply: "not_member" }), "c=1").text();

    expect(html).toContain(`<a class="button" href="${world.env.INVITE_URL}">Join the AutoGPT server</a>`);
    expect(html).not.toContain("Open the AutoGPT server");
  });

  it("leaves the guide out when the badge wasn't saved, or when the link started in Discord", async () => {
    for (const overrides of [{ badgeWritten: false }, { entry: "linked_role" as const, join: "not_attempted" as const }]) {
      const html = await linkedPage(world.env, view(overrides), "c=1").text();

      expect(html).not.toContain("<h2>Add the GitHub Linked badge</h2>");
    }
  });
});
