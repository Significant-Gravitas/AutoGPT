import { beforeEach, describe, expect, it } from "vitest";
import { handleRequest } from "../src/index";
import { allLinks, insertLink, makeWorld, ORIGIN, resetDb, seedTiers, type World } from "./helpers";

let world: World;

beforeEach(async () => {
  await resetDb();
  await seedTiers();
  world = await makeWorld();
});

async function sign(body: string, secret = "webhook-secret"): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const mac = new Uint8Array(await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(body)));
  return `sha256=${[...mac].map((byte) => byte.toString(16).padStart(2, "0")).join("")}`;
}

function pullRequestEvent(action: string, authorId: number, merged = false, repo = "Significant-Gravitas/AutoGPT") {
  return JSON.stringify({
    action,
    repository: { full_name: repo },
    pull_request: { number: 1, merged, user: { id: authorId, login: `user${authorId}` } },
  });
}

async function deliver(body: string, options: { event?: string; signature?: string | null } = {}) {
  const headers = new Headers({ "Content-Type": "application/json", "X-GitHub-Event": options.event ?? "pull_request" });
  const signature = options.signature === undefined ? await sign(body) : options.signature;
  if (signature !== null) headers.set("X-Hub-Signature-256", signature);
  return handleRequest(
    new Request(`${ORIGIN}/github/webhook`, { method: "POST", headers, body }),
    world.env,
    world.deps,
  );
}

describe("the GitHub webhook", () => {
  it("rejects a delivery with a bad or missing signature before reading it", async () => {
    await insertLink({ discord_id: "d1", github_id: 11 }, world.clock.now);
    const body = pullRequestEvent("opened", 11);

    expect((await deliver(body, { signature: null })).status).toBe(401);
    expect((await deliver(body, { signature: await sign(body, "wrong-secret") })).status).toBe(401);
    expect((await deliver(`${body} `, { signature: await sign(body) })).status).toBe(401);
    expect((await allLinks())[0]?.dirty_since).toBeNull();
  });

  it("marks a linked author on a merge, without calling anything", async () => {
    await insertLink({ discord_id: "d1", github_id: 12 }, world.clock.now - 1000);

    const response = await deliver(pullRequestEvent("closed", 12, true));

    expect(response.status).toBe(204);
    expect((await allLinks())[0]?.dirty_since).toBe(world.clock.now);
    expect(world.net.calls).toEqual([]);
  });

  it("notes that a merge set the mark, and an opened PR alone didn't", async () => {
    await insertLink({ discord_id: "dOpen", github_id: 15 }, world.clock.now);
    await insertLink({ discord_id: "dMerge", github_id: 16 }, world.clock.now);

    await deliver(pullRequestEvent("opened", 15));
    await deliver(pullRequestEvent("opened", 16));
    await deliver(pullRequestEvent("closed", 16, true));
    await deliver(pullRequestEvent("opened", 16));

    const rows = await allLinks();
    expect(rows.find((row) => row.discord_id === "dOpen")?.dirty_merge).toBe(0);
    expect(rows.find((row) => row.discord_id === "dMerge")?.dirty_merge).toBe(1);
  });

  it("marks a linked author when they open a PR, and keeps the first mark's time", async () => {
    const first = world.clock.now;
    await insertLink({ discord_id: "d1", github_id: 13 }, first);
    await deliver(pullRequestEvent("opened", 13));
    world.clock.advance(60_000);

    await deliver(pullRequestEvent("opened", 13));

    expect((await allLinks())[0]?.dirty_since).toBe(first);
  });

  it("ignores a PR closed without merging", async () => {
    await insertLink({ discord_id: "d1", github_id: 14 }, world.clock.now);

    const response = await deliver(pullRequestEvent("closed", 14, false));

    expect(response.status).toBe(204);
    expect((await allLinks())[0]?.dirty_since).toBeNull();
  });

  it("writes nothing for an author who hasn't linked", async () => {
    const response = await deliver(pullRequestEvent("closed", 15, true));

    expect(response.status).toBe(204);
    expect(await allLinks()).toEqual([]);
    expect(world.net.calls).toEqual([]);
  });

  it("ignores other repositories and other events, and answers ping", async () => {
    await insertLink({ discord_id: "d1", github_id: 16 }, world.clock.now);

    expect((await deliver(pullRequestEvent("opened", 16, false, "someone/else"))).status).toBe(204);
    expect((await deliver(pullRequestEvent("opened", 16), { event: "issues" })).status).toBe(204);
    const ping = await deliver(JSON.stringify({ zen: "Keep it logically awesome." }), { event: "ping" });
    expect(ping.status).toBe(200);
    expect((await allLinks())[0]?.dirty_since).toBeNull();
  });

  it("only accepts POST", async () => {
    const response = await handleRequest(new Request(`${ORIGIN}/github/webhook`), world.env, world.deps);
    expect(response.status).toBe(405);
  });
});
