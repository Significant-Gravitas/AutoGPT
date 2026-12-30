import { beforeEach, describe, expect, it } from "vitest";
import { handleRequest } from "../src/index";
import { allLinks, insertLink, makeWorld, ORIGIN, resetDb, seedTiers, type World } from "./helpers";

let world: World;

beforeEach(async () => {
  await resetDb();
  await seedTiers();
  world = await makeWorld();
  await insertLink({ discord_id: "d1", github_id: 601, merged_prs: 6, opened_prs: 7 }, world.clock.now);
});

function ask(body: string, init: { token?: string | null; method?: string } = {}): Promise<Response> {
  const token = init.token === undefined ? "link-state-token" : init.token;
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (token !== null) headers.Authorization = `Bearer ${token}`;
  const method = init.method ?? "POST";
  return handleRequest(
    new Request(`${ORIGIN}/link-state`, { method, headers, body: method === "GET" ? undefined : body }),
    world.env,
    world.deps,
  );
}

describe("/link-state", () => {
  it("41. says whether a GitHub id has linked, with no outbound call and no write", async () => {
    const before = JSON.stringify(await allLinks());

    const yes = await ask(JSON.stringify({ github_id: 601 }));
    const no = await ask(JSON.stringify({ github_id: 602 }));

    expect(yes.status).toBe(200);
    expect(await yes.json()).toEqual({ linked: true });
    expect(yes.headers.get("Cache-Control")).toBe("no-store");
    expect(await no.json()).toEqual({ linked: false });
    expect(world.net.calls).toEqual([]);
    expect(JSON.stringify(await allLinks())).toBe(before);
  });

  it("42. refuses a missing or wrong token, a bad id and other methods; the stats token doesn't open it", async () => {
    const good = JSON.stringify({ github_id: 601 });

    expect((await ask(good, { token: null })).status).toBe(401);
    expect((await ask(good, { token: "wrong" })).status).toBe(401);
    expect((await ask(good, { token: "stats-token" })).status).toBe(401);

    for (const body of [
      "{}",
      "not json",
      "null",
      JSON.stringify({ github_id: 0 }),
      JSON.stringify({ github_id: -4 }),
      JSON.stringify({ github_id: 1.5 }),
      JSON.stringify({ github_id: "601" }),
      JSON.stringify({ github_id: 601, padding: "x".repeat(300) }),
    ]) {
      expect((await ask(body)).status, body.slice(0, 40)).toBe(400);
    }

    const get = await ask("", { method: "GET" });
    expect(get.status).toBe(405);
    expect(get.headers.get("Allow")).toBe("POST");
  });

  it("checks the token before reading the body", async () => {
    const response = await ask("not json", { token: "wrong" });
    expect(response.status).toBe(401);
  });

  it("refuses everyone when no token is configured", async () => {
    world.env.LINK_STATE_TOKEN = "";
    expect((await ask(JSON.stringify({ github_id: 601 }), { token: "" })).status).toBe(401);
    expect((await ask(JSON.stringify({ github_id: 601 }))).status).toBe(401);
  });
});
