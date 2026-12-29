import { readFileSync } from "node:fs";
import { createDevvitTest } from "@devvit/test/server/vitest";
import { describe, expect, it } from "vitest";
import { DEFAULTS, EVERY_RELEASE, PINGED_RELEASES } from "../src/releases/config";
import { ENDPOINTS, REMOVE_FORM, SYNC_FORM } from "../src/router";
import { TAG, makeWorld, tick } from "./world";

// devvit.json is what Reddit runs and reviews; the code has to agree with it.

const config = JSON.parse(readFileSync(new URL("../devvit.json", import.meta.url), "utf8"));
const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));
// r/AutoGPT's install, for the check that needs a run.
const home = createDevvitTest({ subredditName: "AutoGPT", subredditId: "t5_autogpt", settings: { releasesAutoPost: true } });

describe("devvit.json", () => {
  it("names the app autogpt-official-bot, a name Devvit accepts", () => {
    expect(config.name).toBe("autogpt-official-bot");
    expect(config.name).toMatch(/^[a-z][a-z0-9-]{2,19}$/);
  });

  it("asks for Redis, the Reddit API and fetch to api.github.com only", () => {
    expect(config.permissions).toEqual({ http: { enable: true, domains: ["api.github.com"] }, redis: true, reddit: true });
  });

  it("runs the check at 7, 22, 37 and 52 minutes past each hour", () => {
    expect(config.scheduler.tasks).toEqual({
      "check-releases": { endpoint: ENDPOINTS.schedule, cron: "7,22,37,52 * * * *" },
    });
  });

  home("runs the check at the minutes where the hourly reads of a release's ping records fall: its first run of the hour, until its next", async () => {
    const minutes = String(config.scheduler.tasks["check-releases"].cron).split(" ")[0].split(",").map(Number);
    const world = makeWorld();
    // Over 2 hours old, so its records are read once an hour.
    world.github.add(TAG, { hoursAgo: 5 });
    const read: number[] = [];
    for (const minute of [minutes[0], minutes[1] - 1, ...minutes.slice(1)]) {
      world.clock.now = Date.UTC(2026, 11, 19, 12, minute);
      const before = world.github.requests.length;
      await tick(world, 0);
      if (world.github.requests.slice(before).some((request) => request.url.includes("/deployments?"))) read.push(minute);
    }
    expect(read).toEqual([minutes[0], minutes[1] - 1]);
  });

  it("names only endpoints the server answers, and every one it answers", () => {
    const named = [
      ...Object.values(config.scheduler.tasks).map((task) => (task as { endpoint: string }).endpoint),
      ...config.menu.items.map((item: { endpoint: string }) => item.endpoint),
      ...(Object.values(config.forms) as string[]),
    ];
    expect(named.sort()).toEqual(Object.values(ENDPOINTS).sort());
    expect(config.forms).toEqual({ syncRelease: ENDPOINTS.syncForm, removeRelease: ENDPOINTS.removeForm });
    expect(SYNC_FORM.fields.map((field) => ("name" in field ? field.name : ""))).toEqual(["tag"]);
    expect(REMOVE_FORM.fields.map((field) => ("name" in field ? field.name : ""))).toEqual(["tag"]);
  });

  it("puts the menu items in the subreddit menu, for moderators", () => {
    for (const item of config.menu.items) {
      expect(item, item.label).toMatchObject({ forUserType: "moderator", location: "subreddit" });
    }
  });

  it("gives the moderators' settings the defaults the code uses", () => {
    const subreddit = config.settings.subreddit;
    expect(Object.fromEntries(Object.entries(subreddit).map(([key, value]) => [key, (value as { defaultValue: unknown }).defaultValue]))).toEqual(
      DEFAULTS,
    );
    expect(config.settings.global).toEqual({
      githubToken: expect.objectContaining({ type: "string", isSecret: true }),
      paused: expect.objectContaining({ type: "string", defaultValue: "" }),
      testSubreddit: expect.objectContaining({ type: "string", defaultValue: "" }),
      testRepository: expect.objectContaining({ type: "string", defaultValue: "" }),
    });
    // Devvit refuses a secret with a default.
    expect(config.settings.global.githubToken).not.toHaveProperty("defaultValue");
  });

  it("offers which releases post by themselves: those Discord pinged for, the default, or every release with highlights", () => {
    const setting = config.settings.subreddit.releasesByThemselves;
    expect(setting).toMatchObject({ type: "select", defaultValue: PINGED_RELEASES });
    expect(setting.options.map((option: { value: string }) => option.value)).toEqual([PINGED_RELEASES, EVERY_RELEASE]);
  });

  it("runs the bundle the build writes", () => {
    expect(`${config.server.dir}/${config.server.entry}`).toBe("dist/server/index.cjs");
    expect(pkg.scripts.build).toContain("--outfile=dist/server/index.cjs");
    expect(config.scripts.build).toBe("pnpm run build");
  });
});
