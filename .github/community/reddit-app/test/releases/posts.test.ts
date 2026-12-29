import { redis } from "@devvit/web/server";
import { createDevvitTest } from "@devvit/test/server/vitest";
import { describe, expect } from "vitest";
import { DAY, HOUR, MINUTE } from "../../src/env";
import { PAUSED } from "../../src/releases/run";
import { forgetReads, readRecords, saveRecord, type ReleaseRecord } from "../../src/releases/store";
import { ENDPOINTS } from "../../src/router";
import { NOTES, NOW, TAG, highlightsNotes, makeWorld, menu, tick, type World } from "../world";

// r/AutoGPT's install, the home: it reads GitHub and writes the release posts.
// It has the settings r/AutoGPT uses, but with every release with highlights
// posting by itself; pings.test.ts has the default, the releases Discord
// pinged for.
const test = createDevvitTest({
  subredditName: "AutoGPT",
  subredditId: "t5_autogpt",
  settings: { releasesAutoPost: true, releasesHighlightDays: 14, releasesByThemselves: ["every"] },
});
// Devvit's private test subreddit, in test mode.
const inTestSubreddit = createDevvitTest({
  subredditName: "TestSub",
  subredditId: "t5_testsub",
  settings: { testSubreddit: "r/testsub", testRepository: "someone/scratch", releasesByThemselves: ["every"] },
});
const TAG_2 = "autogpt-platform-beta-v0.12.6";
const NO_HIGHLIGHTS = "## 🔥 What's New?\n\n- **#3** - Fix a typo\n";

async function record(tag = TAG): Promise<ReleaseRecord | undefined> {
  return (await readRecords()).get(tag);
}

async function posted(world: World, tag = TAG, hoursAgo = 1) {
  world.github.add(tag, { hoursAgo });
  await tick(world);
  const post = world.reddit.own().at(-1);
  if (!post) throw new Error("nothing was posted");
  return post;
}

function subjects(world: World): string[] {
  return world.reddit.notes.map((note) => note.subject);
}

function highlighted(...postIds: string[]): { postId: string; until: Date }[] {
  return postIds.map((postId) => ({ postId, until: new Date(NOW + DAY) }));
}

describe("a release with no record", () => {
  test("posts within 15 minutes when it has highlights and is under 24 hours old, with the flair and a highlight", async () => {
    const world = makeWorld();
    world.github.add(TAG, { hoursAgo: 23 });
    await tick(world);
    const [post] = world.reddit.own();
    expect(post.title).toBe("AutoGPT Platform v0.12.5 is out");
    expect(post.body).toContain("- **Faster sign-up.** Fewer steps. (#1)");
    expect(post.flairId).toBe("flair-release");
    expect(world.reddit.highlights).toEqual([{ postId: post.id, until: new Date(world.clock.now + 14 * DAY) }]);
    expect(world.reddit.userFlair.get("autogpt-official-bot")).toBe("flair-bot");
    expect(await record()).toMatchObject({ status: "posted", postId: post.id, highlighted: true });
    expect(world.reddit.notes).toEqual([]);

    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
    expect(post.edits).toBe(0);
  });

  test("posts nothing when it is over 24 hours old; a moderator's sync posts it", async () => {
    const world = makeWorld();
    world.github.add(TAG, { hoursAgo: 25 });
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect((await record())?.status).toBe("seen");
    expect(world.reddit.notes).toEqual([]);

    const reply = await menu(world, ENDPOINTS.syncForm, { tag: TAG });
    expect(reply.showToast).toBe("Posted AutoGPT Platform v0.12.5.");
    expect(world.reddit.own()).toHaveLength(1);
    expect(world.reddit.highlights).toHaveLength(1);
  });

  test("posts nothing without usable highlights, and posts once they're added within 24 hours", async () => {
    const world = makeWorld();
    const release = world.github.add(TAG, { notes: NO_HIGHLIGHTS });
    world.github.add(TAG_2, { notes: "## ✨ Highlights\n\n## Next\n" });
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect((await record())?.status).toBe("seen");
    expect((await record(TAG_2))?.status).toBe("seen");

    release.body = NOTES;
    await tick(world);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.12.5 is out"]);
  });

  test("is never a prerelease, a draft or another kind of tag", async () => {
    const world = makeWorld();
    world.github.add(TAG, { prerelease: true });
    world.github.add(TAG_2, { draft: true });
    world.github.add("local-executor-v1.0.0");
    world.github.add("preview-seed-fixture");
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect([...(await readRecords()).keys()]).toEqual([]);

    // A prerelease promoted within 24 hours posts.
    world.github.release(TAG).prerelease = false;
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
  });
});

describe("a posted release", () => {
  test("has its post edited when the notes change", async () => {
    const world = makeWorld();
    const post = await posted(world);
    world.github.release(TAG).body = highlightsNotes("**Faster sign-up.** Far fewer steps. (#1)");
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
    expect(post.edits).toBe(1);
    expect(post.body).toContain("Far fewer steps");

    // An edit outside the Highlights section changes nothing.
    world.github.release(TAG).body = `${world.github.release(TAG).body}\n- **#4** - Another fix\n`;
    await tick(world);
    expect(post.edits).toBe(1);
  });

  test("is cut down to its links when the highlights go, and comes back when they return", async () => {
    const world = makeWorld();
    const post = await posted(world);
    const full = post.body;
    world.github.release(TAG).body = NO_HIGHLIGHTS;
    await tick(world);
    expect(post.body.startsWith("[Full release notes](https://github.com/Significant-Gravitas/AutoGPT/releases/tag/")).toBe(true);
    expect(post.body).not.toContain("Faster sign-up");
    expect(post.removed).toBe(false);

    world.github.release(TAG).body = NOTES;
    await tick(world);
    expect(post.body).toBe(full);
    expect(world.reddit.notes).toEqual([]);
  });

  test("loses its post and its highlight when the release is missing on two runs in a row and its tag confirms it", async () => {
    const world = makeWorld();
    const post = await posted(world);
    world.github.remove(TAG);
    await tick(world);
    expect(post.removed).toBe(false);
    expect((await record())?.missing).toBe(1);

    await tick(world);
    expect(post).toMatchObject({ removed: true, removedBy: "author" });
    expect(world.reddit.highlights).toEqual([]);
    expect(await record()).toMatchObject({ status: "gone", highlighted: false });
    expect(world.reddit.notes).toEqual([]);
  });

  test("keeps its post when it is missing once, or when its tag still finds it", async () => {
    const world = makeWorld();
    const post = await posted(world);
    world.github.unlisted.add(TAG);
    await tick(world);
    world.github.unlisted.delete(TAG);
    await tick(world);
    world.github.unlisted.add(TAG);
    await tick(world);
    expect((await record())?.missing).toBe(1);

    await tick(world);
    expect(post.removed).toBe(false);
    expect(await record()).toMatchObject({ status: "posted", missing: 0 });
    expect(world.github.requests.filter((request) => request.url.includes("/releases/tags/"))).toHaveLength(1);
  });

  test("keeps its post when 30 newer releases push it off GitHub's newest page", async () => {
    const world = makeWorld();
    const post = await posted(world, TAG, 2);
    for (let i = 0; i < 30; i++) world.github.add(`local-executor-v1.0.${i}`, { hoursAgo: 1 });
    await tick(world);
    await tick(world);
    expect(post.removed).toBe(false);
    expect(await record()).toMatchObject({ status: "posted", missing: 0 });
    expect(world.github.requests.filter((request) => request.url.includes("/releases/tags/"))).toEqual([]);
  });

  test("gets the same post back, without its highlight, when the release is published again", async () => {
    const world = makeWorld();
    const post = await posted(world);
    world.github.remove(TAG);
    await tick(world);
    await tick(world);
    expect(post.removed).toBe(true);

    world.github.add(TAG, { notes: highlightsNotes("**Faster sign-up.** Now even faster. (#1)") });
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
    expect(post.removed).toBe(false);
    expect(post.body).toContain("Now even faster");
    expect(await record()).toMatchObject({ status: "posted", highlighted: false });
    expect(world.reddit.highlights).toEqual([]);
  });

  test("loses its post when moved back to draft, and gets it back when published again", async () => {
    const world = makeWorld();
    const post = await posted(world);
    world.github.release(TAG).draft = true;
    await tick(world);
    await tick(world);
    expect(post.removed).toBe(true);

    world.github.release(TAG).draft = false;
    await tick(world);
    expect(post.removed).toBe(false);
    expect((await record())?.status).toBe("posted");
  });

  test("removed with the Remove menu item stays removed whatever happens, until a sync", async () => {
    const world = makeWorld();
    const post = await posted(world);
    expect((await menu(world, ENDPOINTS.removeForm, { tag: TAG })).showToast).toBe(
      "Removed the post for AutoGPT Platform v0.12.5. Sync a release post puts it back.",
    );
    expect(post.removed).toBe(true);
    expect(world.reddit.highlights).toEqual([]);

    world.github.release(TAG).body = highlightsNotes("**Changed.** Text.");
    await tick(world);
    world.github.remove(TAG);
    await tick(world);
    await tick(world);
    world.github.add(TAG, { notes: highlightsNotes("**Back.** Text.") });
    await tick(world);
    expect(post).toMatchObject({ removed: true, edits: 0 });
    expect(world.reddit.own()).toHaveLength(1);
    expect((await record())?.status).toBe("removed");

    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "Put the post for AutoGPT Platform v0.12.5 back and brought it in line with the notes.",
    );
    expect(post.removed).toBe(false);
    expect(post.body).toContain("**Back.**");
    expect((await record())?.status).toBe("posted");
  });
});

describe("when GitHub fails", () => {
  test("the run is skipped, nobody is told, and the app waits until the time GitHub gives", async () => {
    const world = makeWorld();
    world.github.failing = 403;
    // GitHub's limit resets 40 minutes after the first run.
    world.github.failingHeaders = { "x-ratelimit-remaining": "0", "x-ratelimit-reset": String((NOW + 55 * MINUTE) / 1000) };
    await tick(world);
    await tick(world);
    await tick(world);
    expect(world.github.requests).toHaveLength(1);
    expect((await menu(world, ENDPOINTS.checkMenu)).showToast).toBe(
      "GitHub asked the app to wait until 2026-12-19T12:55:00.000Z, so nothing changed yet.",
    );

    world.github.failing = null;
    world.github.add(TAG);
    await tick(world);
    expect(world.github.requests).toHaveLength(2);
    expect(world.reddit.own()).toHaveLength(1);
    expect(world.reddit.notes).toEqual([]);
  });

  test("a Retry-After sets the wait too, and with no time given the next run tries again", async () => {
    const world = makeWorld();
    world.github.failing = 429;
    world.github.failingHeaders = { "retry-after": "1200" };
    await tick(world);
    await tick(world);
    expect(world.github.requests).toHaveLength(1);

    world.github.failing = "timeout";
    await tick(world);
    world.github.failing = 502;
    world.github.failingHeaders = {};
    await tick(world);
    await tick(world);
    expect(world.github.requests).toHaveLength(4);
    expect(world.reddit.calls).toEqual([]);
  });

  test("a wait GitHub gives is never longer than an hour", async () => {
    const waits: Record<string, string>[] = [
      { "x-ratelimit-remaining": "0", "x-ratelimit-reset": String((NOW + 30 * DAY) / 1000) },
      { "retry-after": String((30 * DAY) / 1000) },
    ];
    for (const headers of waits) {
      await redis.del("releases:github:wait-until");
      const world = makeWorld();
      world.github.failing = 403;
      world.github.failingHeaders = headers;
      await tick(world);
      expect((await menu(world, ENDPOINTS.checkMenu)).showToast, JSON.stringify(headers)).toBe(
        "GitHub asked the app to wait until 2026-12-19T13:15:00.000Z, so nothing changed yet.",
      );

      world.github.failing = null;
      world.clock.now += HOUR;
      await tick(world);
      expect(world.github.requests, JSON.stringify(headers)).toHaveLength(2);
    }
  });

  test("a release that came out while reads failed still catches up when Reddit fails on the run that ends the outage", async () => {
    const world = makeWorld();
    await tick(world);
    world.github.failing = 503;
    await tick(world);
    world.clock.now += 2 * DAY;
    world.github.add(TAG, { hoursAgo: 30 });

    world.github.failing = null;
    world.reddit.failures.add("ownPosts");
    await tick(world);
    expect(world.reddit.own()).toEqual([]);

    world.reddit.failures.delete("ownPosts");
    await tick(world);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.12.5 is out"]);
  });

  test("a release from the outage still under 24 hours old keeps its catch-up when posting fails until it's older", async () => {
    const world = makeWorld();
    await tick(world);
    world.github.failing = 503;
    await tick(world);
    world.clock.now += 2 * DAY;
    world.github.add(TAG, { hoursAgo: 20 });
    world.github.failing = null;
    world.reddit.failures.add("ownPosts");
    await tick(world);
    world.clock.now += 5 * HOUR;
    await tick(world);
    expect(world.reddit.own()).toEqual([]);

    world.reddit.failures.delete("ownPosts");
    await tick(world);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.12.5 is out"]);
  });

  test("a catch-up mark belongs to its release: another published later under the same tag doesn't inherit it", async () => {
    const world = makeWorld();
    await tick(world);
    world.github.failing = 503;
    await tick(world);
    world.clock.now += 2 * DAY;
    world.github.add(TAG, { hoursAgo: 30 });
    world.github.failing = null;
    world.reddit.failures.add("ownPosts");
    await tick(world);

    // The release is deleted, and another goes out under its tag after the
    // outage, with other highlights.
    world.github.remove(TAG);
    world.github.add(TAG, { hoursAgo: 1, notes: highlightsNotes("**Different.** Text.") });
    world.clock.now += DAY;
    world.reddit.failures.delete("ownPosts");
    await tick(world);
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
  });

  test("a pause while that retry reads GitHub ends the catch-up", async () => {
    const world = makeWorld();
    await tick(world);
    world.github.failing = 503;
    await tick(world);
    world.clock.now += 2 * DAY;
    world.github.add(TAG, { hoursAgo: 30 });
    world.github.failing = null;
    world.reddit.failures.add("ownPosts");
    await tick(world);
    world.reddit.failures.delete("ownPosts");

    // The schedule finds the app paused while the retry waits on GitHub.
    world.github.during = () => forgetReads();
    await tick(world);
    world.github.during = null;
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    // As for any release that comes out during a pause, it waits for a sync.
    expect(world.reddit.notes).toEqual([]);
  });

  test("a pause while a read is under way leaves nothing that lets a release post by itself late", async () => {
    const world = makeWorld();
    await tick(world);
    world.github.failing = 503;
    // The schedule finds the app paused while this read waits on GitHub.
    world.github.during = () => forgetReads();
    await tick(world);
    world.github.during = null;
    expect(await redis.get("releases:github:failing-since")).toBeFalsy();

    world.clock.now += 2 * DAY;
    world.github.add(TAG, { hoursAgo: 30 });
    world.github.failing = null;
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
  });

  test("a release published while reads failed posts on the first read that works, up to 7 days after it came out", async () => {
    const world = makeWorld();
    await tick(world);
    world.github.failing = "timeout";
    await tick(world);
    world.clock.now += 8 * DAY;
    // Out before the reads failed, during them but over 7 days ago, and during them.
    world.github.add("autogpt-platform-beta-v0.12.3", { hoursAgo: 9 * 24 });
    world.github.add("autogpt-platform-beta-v0.12.4", { hoursAgo: 7 * 24 + 1 });
    world.github.add(TAG, { hoursAgo: 2 * 24 });

    world.github.failing = null;
    await tick(world);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.12.5 is out"]);
    expect(world.reddit.notes).toEqual([]);
  });

  test("the catch-up is for failed reads only: a release published while the app was paused waits for a sync", async ({ mocks }) => {
    const world = makeWorld();
    await tick(world);
    mocks.settings.update({ paused: "on" });
    world.clock.now += 6 * HOUR;
    world.github.add(TAG, { hoursAgo: 0 });
    for (let i = 0; i < 8; i++) await tick(world, 6 * 60);
    mocks.settings.update({ paused: "" });
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect(world.reddit.notes).toEqual([]);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe("Posted AutoGPT Platform v0.12.5.");
  });

  test("the catch-up is for failed reads only: a release published while posting was off waits for a sync", async ({ mocks }) => {
    const world = makeWorld();
    await tick(world);
    mocks.settings.update({ releasesAutoPost: false });
    world.clock.now += HOUR;
    world.github.add(TAG, { hoursAgo: 0 });
    world.clock.now += 3 * DAY;
    await tick(world);
    mocks.settings.update({ releasesAutoPost: true });
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
  });

  test("a pause while reads fail ends the catch-up", async ({ mocks }) => {
    const world = makeWorld();
    await tick(world);
    world.github.failing = 502;
    await tick(world);
    world.github.add(TAG, { hoursAgo: 0 });
    world.clock.now += 2 * DAY;
    mocks.settings.update({ paused: "on" });
    await tick(world);
    mocks.settings.update({ paused: "" });
    world.github.failing = null;
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
  });
});

describe("when something goes wrong on Reddit", () => {
  test("a post the filters hold is never approved by the app: modmail hears once, and it's highlighted once a moderator approves it", async () => {
    for (const heldBy of ["automod_filtered", "reddit", undefined]) {
      await redis.del("releases:records");
      const world = makeWorld();
      world.reddit.heldBy = heldBy;
      world.github.add(TAG);
      await tick(world);
      await tick(world);
      const [post] = world.reddit.own();
      expect(post.removed, String(heldBy)).toBe(true);
      expect(world.reddit.highlights, String(heldBy)).toEqual([]);
      expect(await record()).toMatchObject({ status: "posted", held: true });
      expect(subjects(world), String(heldBy)).toEqual(["The release post for AutoGPT Platform v0.12.5 is waiting for approval"]);
      expect(world.reddit.notes[0].body).toContain("approve it in the mod queue");

      // A moderator approves it.
      Object.assign(post, { removed: false, removedBy: undefined });
      await tick(world);
      expect(world.reddit.highlights.map((item) => item.postId), String(heldBy)).toEqual([post.id]);
      expect(await record()).toMatchObject({ status: "posted", held: false, highlighted: true });
      expect(world.reddit.count("approve"), String(heldBy)).toBe(0);

      // Removed after that, it's reported.
      Object.assign(post, { removed: true, removedBy: "moderator" });
      await tick(world);
      expect(subjects(world).at(-1), String(heldBy)).toBe("The release post for AutoGPT Platform v0.12.5 was removed");
    }
  });

  test("a sync never approves a held post, and says a moderator can", async () => {
    const world = makeWorld();
    world.reddit.heldBy = "automod_filtered";
    world.github.add(TAG);
    await tick(world);
    world.github.release(TAG).body = highlightsNotes("**Changed.** Text.");
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "The post for AutoGPT Platform v0.12.5 is waiting for a moderator to approve it in the mod queue. It now matches the notes.",
    );
    expect(world.reddit.own()[0]).toMatchObject({ removed: true, edits: 1 });
    expect(world.reddit.count("approve")).toBe(0);
  });

  test("a held post stays held when its release goes and comes back", async () => {
    const world = makeWorld();
    world.reddit.heldBy = "reddit";
    world.github.add(TAG);
    await tick(world);
    const [post] = world.reddit.own();
    world.github.remove(TAG);
    await tick(world);
    await tick(world);
    expect(await record()).toMatchObject({ status: "gone", held: true });

    world.github.add(TAG);
    await tick(world);
    expect(await record()).toMatchObject({ status: "posted", held: true });
    expect(post.removed).toBe(true);
    expect(world.reddit.count("approve")).toBe(0);
  });

  test("a post a moderator removes is left removed and reported, and a sync puts it back", async () => {
    const world = makeWorld();
    const post = await posted(world);
    Object.assign(post, { removed: true, removedBy: "moderator" });
    world.github.release(TAG).body = highlightsNotes("**Changed.** Text.");
    await tick(world);
    expect(post).toMatchObject({ removed: true, edits: 0 });
    expect(world.reddit.count("approve")).toBe(0);
    expect(subjects(world)).toEqual(["The release post for AutoGPT Platform v0.12.5 was removed"]);
    expect(world.reddit.notes[0].body).toContain(`with the tag \`${TAG}\``);

    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "Put the post for AutoGPT Platform v0.12.5 back and brought it in line with the notes.",
    );
    expect(post).toMatchObject({ removed: false, edits: 1 });
    expect((await record())?.status).toBe("posted");
  });

  test("a post Reddit removes is left removed and reported, and the app never puts it back", async () => {
    const world = makeWorld();
    const post = await posted(world);
    Object.assign(post, { removed: true, removedBy: "anti_evil_ops" });
    await tick(world);
    expect(subjects(world)).toEqual(["The release post for AutoGPT Platform v0.12.5 was removed"]);
    expect(world.reddit.notes[0].body).toContain("never puts back a post that Reddit removed");

    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "Reddit removed the post for AutoGPT Platform v0.12.5, so the app can't put it back.",
    );
    expect(post.removed).toBe(true);
    expect(world.reddit.count("approve")).toBe(0);
    expect((await record())?.status).toBe("removed");
  });

  test("a post Reddit removed while its release was gone stays removed when the release returns", async () => {
    const world = makeWorld();
    const post = await posted(world);
    world.github.remove(TAG);
    await tick(world);
    await tick(world);
    Object.assign(post, { removedBy: "anti_evil_ops" });
    world.github.add(TAG);
    await tick(world);
    expect(post.removed).toBe(true);
    expect(world.reddit.count("approve")).toBe(0);
    expect((await record())?.status).toBe("removed");
  });

  test("a post a moderator removed before its release went is left removed and reported, and stays down when the release returns", async () => {
    const world = makeWorld();
    const post = await posted(world);
    Object.assign(post, { removed: true, removedBy: "moderator" });
    world.github.remove(TAG);
    await tick(world);
    await tick(world);
    expect(world.reddit.count("remove")).toBe(0);
    expect(world.reddit.highlights).toEqual([]);
    expect(await record()).toMatchObject({ status: "removed", highlighted: false });
    expect(subjects(world)).toEqual(["The release post for AutoGPT Platform v0.12.5 was removed"]);

    world.github.add(TAG);
    await tick(world);
    expect(post).toMatchObject({ removed: true, removedBy: "moderator" });
    expect(world.reddit.count("approve")).toBe(0);
    expect((await record())?.status).toBe("removed");
  });

  test("a held post a moderator removes from the mod queue is recorded as removed and reported, and isn't read again", async () => {
    const world = makeWorld();
    world.reddit.heldBy = "automod_filtered";
    world.github.add(TAG);
    await tick(world);
    const [post] = world.reddit.own();
    expect(await record()).toMatchObject({ status: "posted", held: true });

    post.removedBy = "moderator";
    await tick(world);
    expect(await record()).toMatchObject({ status: "removed", held: false });
    expect(subjects(world).at(-1)).toBe("The release post for AutoGPT Platform v0.12.5 was removed");
    const reads = world.reddit.count("readPost");
    await tick(world);
    expect(world.reddit.count("readPost")).toBe(reads);
    expect(world.reddit.count("approve")).toBe(0);
  });

  test("a post the filters take while its release is gone isn't approved by the app when the release returns", async () => {
    const world = makeWorld();
    const post = await posted(world);
    world.github.remove(TAG);
    Object.assign(post, { removed: true, removedBy: "reddit" });
    await tick(world);
    await tick(world);
    expect(await record()).toMatchObject({ status: "gone", held: true });

    world.github.add(TAG);
    await tick(world);
    expect(post.removed).toBe(true);
    expect(world.reddit.count("approve")).toBe(0);
    expect(await record()).toMatchObject({ status: "posted", held: true });
  });

  test("a held post a moderator approved just before its release went comes back with the release", async () => {
    const world = makeWorld();
    world.reddit.heldBy = "reddit";
    world.github.add(TAG);
    await tick(world);
    const [post] = world.reddit.own();
    Object.assign(post, { removed: false, removedBy: undefined });
    world.github.remove(TAG);
    await tick(world);
    await tick(world);
    expect(await record()).toMatchObject({ status: "gone", held: false });

    world.github.add(TAG);
    await tick(world);
    expect(post.removed).toBe(false);
    expect(await record()).toMatchObject({ status: "posted", held: false });
  });

  test("Remove says when the post is already removed, and leaves it as it is", async () => {
    const world = makeWorld();
    const post = await posted(world);
    Object.assign(post, { removed: true, removedBy: "moderator" });
    expect((await menu(world, ENDPOINTS.removeForm, { tag: TAG })).showToast).toBe("The post for AutoGPT Platform v0.12.5 is already removed.");
    expect(post.removedBy).toBe("moderator");
    expect(world.reddit.count("remove")).toBe(0);
    expect((await record())?.status).toBe("removed");
  });

  test("a post a moderator removes again while its release is gone stays down when the release returns, until a sync", async () => {
    const world = makeWorld();
    const post = await posted(world);
    world.github.remove(TAG);
    await tick(world);
    await tick(world);
    expect((await record())?.status).toBe("gone");

    post.removedBy = "moderator";
    world.github.add(TAG);
    await tick(world);
    expect(post).toMatchObject({ removed: true, removedBy: "moderator" });
    expect(world.reddit.count("approve")).toBe(0);
    expect((await record())?.status).toBe("removed");
    expect(subjects(world)).toEqual(["The release post for AutoGPT Platform v0.12.5 was removed"]);
    expect(world.reddit.notes[0].body).toContain("removed by a moderator");

    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe("Put the post for AutoGPT Platform v0.12.5 back.");
    expect(post.removed).toBe(false);
  });

  test("a sync after a moderator approves a held post gives the post its highlight", async () => {
    const world = makeWorld();
    world.reddit.heldBy = "automod_filtered";
    world.github.add(TAG);
    await tick(world);
    const [post] = world.reddit.own();
    expect(await record()).toMatchObject({ held: true, highlighted: false });

    Object.assign(post, { removed: false, removedBy: undefined });
    await menu(world, ENDPOINTS.syncForm, { tag: TAG });
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([post.id]);
    expect(await record()).toMatchObject({ status: "posted", held: false, highlighted: true });
    expect(world.reddit.count("approve")).toBe(0);
  });

  test("a post held again after a moderator approved it is noted again", async () => {
    const world = makeWorld();
    world.reddit.heldBy = "automod_filtered";
    world.github.add(TAG);
    await tick(world);
    const [post] = world.reddit.own();
    Object.assign(post, { removed: false, removedBy: undefined });
    await tick(world);
    Object.assign(post, { removed: true, removedBy: "automod_filtered" });
    await tick(world);
    expect(subjects(world)).toEqual([
      "The release post for AutoGPT Platform v0.12.5 is waiting for approval",
      "The release post for AutoGPT Platform v0.12.5 is waiting for approval",
    ]);
  });

  test("a post held again after a moderator approved it, found by a sync, is noted again", async () => {
    const world = makeWorld();
    world.reddit.heldBy = "automod_filtered";
    world.github.add(TAG);
    await tick(world);
    const [post] = world.reddit.own();
    Object.assign(post, { removed: false, removedBy: undefined });
    await tick(world);
    expect(await record()).toMatchObject({ held: false });

    Object.assign(post, { removed: true, removedBy: "automod_filtered" });
    await menu(world, ENDPOINTS.syncForm, { tag: TAG });
    expect(await record()).toMatchObject({ held: true });
    await tick(world);
    expect(subjects(world)).toEqual([
      "The release post for AutoGPT Platform v0.12.5 is waiting for approval",
      "The release post for AutoGPT Platform v0.12.5 is waiting for approval",
    ]);
  });

  test("a held post's note that didn't go out goes on a later run, once", async () => {
    const world = makeWorld();
    world.reddit.heldBy = "reddit";
    world.reddit.failures.add("sendModNote");
    world.github.add(TAG);
    await tick(world);
    expect(world.reddit.notes).toEqual([]);
    expect(await record()).toMatchObject({ status: "posted", held: true });

    world.reddit.failures.delete("sendModNote");
    await tick(world);
    await tick(world);
    expect(subjects(world)).toEqual(["The release post for AutoGPT Platform v0.12.5 is waiting for approval"]);
  });

  test("a post that fails stops the release, says so once, and a sync posts it", async () => {
    const world = makeWorld();
    world.reddit.failures.add("submit");
    world.github.add(TAG);
    await tick(world);
    expect((await record())?.status).toBe("unknown");
    expect(subjects(world)).toEqual(["Check the release post for AutoGPT Platform v0.12.5"]);

    world.reddit.failures.delete("submit");
    await tick(world);
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect(world.reddit.notes).toHaveLength(1);

    await menu(world, ENDPOINTS.syncForm, { tag: TAG });
    expect(world.reddit.own()).toHaveLength(1);
    expect((await record())?.status).toBe("posted");
  });

  test("a post whose answer was lost is found by its title on the sync, not posted twice", async () => {
    const world = makeWorld();
    world.reddit.failures.add("submit-lost");
    world.github.add(TAG);
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
    expect((await record())?.status).toBe("unknown");

    world.reddit.failures.delete("submit-lost");
    const reply = await menu(world, ENDPOINTS.syncForm, { tag: TAG });
    expect(reply.showToast).toContain("Found the post for AutoGPT Platform v0.12.5 already up, and took it over.");
    expect(world.reddit.own()).toHaveLength(1);
    expect(await record()).toMatchObject({ status: "posted", postId: world.reddit.own()[0].id });
  });

  test("a run that stopped between pending and the post leaves the release to a person", async () => {
    const world = makeWorld();
    world.github.add(TAG);
    const release = world.github.release(TAG);
    await saveRecord(TAG, {
      releaseId: release.id,
      createdAt: release.created_at,
      status: "pending",
      digest: "",
      missing: 0,
      highlighted: false,
      held: false,
    });
    await tick(world);
    expect(world.reddit.count("submit")).toBe(0);
    expect((await record())?.status).toBe("unknown");
    expect(subjects(world)).toEqual(["Check the release post for AutoGPT Platform v0.12.5"]);
  });

  test("a failed flair lookup, a failed highlight and a failed Bot flair keep the post and say what to set by hand", async () => {
    const world = makeWorld();
    world.reddit.failures.add("postFlairId");
    world.reddit.failures.add("highlight");
    world.reddit.failures.add("setUserFlair");
    const post = await posted(world);
    expect(post.flairId).toBeUndefined();
    expect(post.removed).toBe(false);
    expect(subjects(world)).toEqual(["Finish the release post for AutoGPT Platform v0.12.5 by hand"]);
    const { body } = world.reddit.notes[0];
    expect(body).toContain('the post has no "Release" flair. Set it by hand.');
    expect(body).toContain("Highlighting the post failed");
    expect(body).toContain('"Bot" user flair failed');
    expect(body).toContain(`https://www.reddit.com/r/AutoGPT/comments/${post.id.slice(3)}/`);
  });

  test("a subreddit without a Bot user flair isn't told about it", async () => {
    const world = makeWorld();
    world.reddit.userFlairs = [];
    await posted(world);
    expect(world.reddit.userFlair.size).toBe(0);
    expect(world.reddit.notes).toEqual([]);
  });

  test("highlights added after 24 hours post nothing, and modmail hears once to run a sync", async () => {
    const world = makeWorld();
    const release = world.github.add(TAG, { notes: NO_HIGHLIGHTS, hoursAgo: 2 });
    await tick(world);
    world.clock.now += DAY;
    release.body = NOTES;
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect(subjects(world)).toEqual(["AutoGPT Platform v0.12.5 wasn't posted"]);
    expect(world.reddit.notes[0].body).toContain(`with the tag \`${TAG}\``);

    release.body = highlightsNotes("**Another.** Edit.");
    await tick(world);
    expect(world.reddit.notes).toHaveLength(1);
  });

  test("a release first seen already old with highlights posts nothing and says nothing", async () => {
    const world = makeWorld();
    world.github.add(TAG, { hoursAgo: 48 });
    await tick(world);
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect(world.reddit.notes).toEqual([]);
  });

  test("notes never quote the release notes", async () => {
    const world = makeWorld();
    world.reddit.postFlairs = [];
    world.reddit.failures.add("highlight");
    world.github.add(TAG, { notes: highlightsNotes("**MARKER-TEXT.** From the notes.") });
    await tick(world);
    expect(world.reddit.notes).toHaveLength(2);
    expect(JSON.stringify(world.reddit.notes)).not.toContain("MARKER-TEXT");
  });
});

describe("no double posts", () => {
  test("a post already up with the same title is taken over, as after a reinstall wiped the records", async () => {
    const world = makeWorld();
    const id = await world.reddit.submit("AutoGPT", "AutoGPT Platform v0.12.5 is out", "old body");
    world.github.add(TAG);
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
    expect(world.reddit.post(id).body).toContain("Faster sign-up");
    expect(await record()).toMatchObject({ status: "posted", postId: id, highlighted: false });
  });

  test("a beta and a final tag of one version get a post each, and one going takes only its own down", async () => {
    const world = makeWorld();
    const beta = await posted(world, "autogpt-platform-beta-v1.0.0", 3);
    const final = await posted(world, "autogpt-platform-v1.0.0", 1);
    expect(final.id).not.toBe(beta.id);
    expect(final.title).toBe(beta.title);

    world.github.remove("autogpt-platform-beta-v1.0.0");
    await tick(world);
    await tick(world);
    expect(beta.removed).toBe(true);
    expect(final.removed).toBe(false);
    expect((await record("autogpt-platform-v1.0.0"))?.status).toBe("posted");
  });

  test("another run holding the lock stops this one before it reads GitHub", async () => {
    const world = makeWorld();
    world.github.add(TAG);
    await redis.set("releases:lock", "another run");
    await tick(world);
    expect(world.github.requests).toEqual([]);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe("Another check is running. Try again in a minute.");
    await redis.del("releases:lock");
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
  });
});

describe("highlights", () => {
  test("move to the newest release's post, and an ended or removed one is never put back", async () => {
    const world = makeWorld();
    const first = await posted(world, TAG);
    const second = await posted(world, TAG_2);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([second.id]);
    expect((await record(TAG))?.highlighted).toBe(false);

    // A person takes the highlight off; the next release doesn't touch it.
    world.reddit.highlights = [];
    const unhighlights = world.reddit.count("unhighlight");
    const third = await posted(world, "autogpt-platform-beta-v0.12.7");
    expect(world.reddit.count("unhighlight")).toBe(unhighlights);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([third.id]);
    expect(first.id).not.toBe(second.id);
  });

  test("stay on the newest release's post when an older release is synced", async () => {
    const world = makeWorld();
    world.github.add("autogpt-platform-beta-v0.12.4", { hoursAgo: 72 });
    await tick(world);
    const newest = await posted(world, TAG);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: "autogpt-platform-beta-v0.12.4" })).showToast).toBe(
      "Posted AutoGPT Platform v0.12.4.",
    );
    expect(world.reddit.own()).toHaveLength(2);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([newest.id]);
    expect((await record("autogpt-platform-beta-v0.12.4"))?.highlighted).toBe(false);
  });

  test("drop the app's own earlier one before counting, so a new release fits beside five others", async () => {
    const world = makeWorld();
    world.reddit.highlights = highlighted("t3_a", "t3_b", "t3_c", "t3_d", "t3_e");
    await posted(world, TAG);
    const second = await posted(world, TAG_2);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual(["t3_a", "t3_b", "t3_c", "t3_d", "t3_e", second.id]);
    expect(world.reddit.notes).toEqual([]);
  });

  test("never add a seventh: with six up, the post isn't highlighted and modmail hears once", async () => {
    const world = makeWorld();
    world.reddit.highlights = highlighted("t3_a", "t3_b", "t3_c", "t3_d", "t3_e", "t3_f");
    await posted(world, TAG);
    await posted(world, TAG_2);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual(["t3_a", "t3_b", "t3_c", "t3_d", "t3_e", "t3_f"]);
    expect(world.reddit.count("highlight")).toBe(0);
    expect(subjects(world)).toEqual(["Release posts aren't highlighted: the highlights are full"]);
    expect((await record(TAG_2))?.highlighted).toBe(false);

    // A moderator takes one off: the next release's post takes its place.
    world.reddit.highlights = highlighted("t3_a", "t3_b", "t3_c", "t3_d", "t3_e");
    const third = await posted(world, "autogpt-platform-beta-v0.12.7");
    expect(world.reddit.highlights.at(-1)?.postId).toBe(third.id);
    expect(world.reddit.notes).toHaveLength(1);
  });

  test("count one a moderator adds while the app takes its own off", async () => {
    const world = makeWorld();
    world.reddit.highlights = highlighted("t3_a", "t3_b", "t3_c", "t3_d", "t3_e");
    const first = await posted(world, TAG);
    expect(world.reddit.highlights.at(-1)?.postId).toBe(first.id);
    world.reddit.duringUnhighlight = () => world.reddit.highlights.push(...highlighted("t3_f"));
    const second = await posted(world, TAG_2);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual(["t3_a", "t3_b", "t3_c", "t3_d", "t3_e", "t3_f"]);
    expect(world.reddit.highlights.map((item) => item.postId)).not.toContain(second.id);
    expect(subjects(world)).toEqual(["Release posts aren't highlighted: the highlights are full"]);
  });

  test("are off at 0 days", async ({ mocks }) => {
    mocks.settings.update({ releasesHighlightDays: 0 });
    const world = makeWorld();
    await posted(world);
    expect(world.reddit.count("highlight")).toBe(0);
    expect(world.reddit.count("highlightedPostIds")).toBe(0);
    expect(world.reddit.notes).toEqual([]);
  });
});

describe("settings", () => {
  test("posting off reads nothing and posts nothing", async ({ mocks }) => {
    mocks.settings.update({ releasesAutoPost: false });
    const world = makeWorld();
    world.github.add(TAG);
    await tick(world);
    expect(world.github.requests).toEqual([]);
    expect((await menu(world, ENDPOINTS.checkMenu)).showToast).toBe("Posting releases automatically is off in the app's settings.");
    // A moderator's sync still works.
    await menu(world, ENDPOINTS.syncForm, { tag: TAG });
    expect(world.reddit.own()).toHaveLength(1);
  });

  test("the default footer's link is tagged r-autogpt, and notes go to r/AutoGPT's modmail", async () => {
    const world = makeWorld();
    world.reddit.postFlairs = [];
    const post = await posted(world);
    expect(post.subredditName).toBe("AutoGPT");
    expect(post.body).toContain(
      "(https://agpt.co/?utm_source=reddit&utm_medium=social&utm_campaign=shipped&utm_content=r-autogpt)",
    );
    expect(world.reddit.notes.map((note) => note.subredditId)).toEqual(["t5_autogpt"]);
  });

  test("the footer and flair come from the moderators' settings", async ({ mocks }) => {
    mocks.settings.update({ releasesFooter: "Ask in [our thread](https://agpt.co/?from=r-{subreddit}).", releasesFlair: "release" });
    const world = makeWorld();
    const post = await posted(world);
    expect(post.body).toContain("\n\nAsk in [our thread](https://agpt.co/?from=r-autogpt).\n\n");
    expect(post.flairId).toBe("flair-release");
  });
});

describe("test mode", () => {
  inTestSubreddit("makes the test subreddit the home: it reads the test repository and posts without the switch", async () => {
    const world = makeWorld("someone/scratch");
    const post = await posted(world, "autogpt-platform-v9.9.1");
    expect(post.subredditName).toBe("TestSub");
    expect(post.body).toContain("(https://github.com/someone/scratch/releases/tag/autogpt-platform-v9.9.1)");
    expect(world.github.requests.every((request) => request.url.includes("/repos/someone/scratch/"))).toBe(true);
  });

  inTestSubreddit("is off when the test repository isn't owner/name", async ({ mocks }) => {
    mocks.settings.update({ testRepository: "https://github.com/someone/scratch" });
    const world = makeWorld("someone/scratch");
    world.github.add("autogpt-platform-v9.9.1");
    await tick(world);
    expect(world.github.requests).toEqual([]);
    expect(world.reddit.own()).toEqual([]);
  });

  test("changes nothing in any other subreddit", async ({ mocks }) => {
    mocks.settings.update({ releasesAutoPost: false, testSubreddit: "elsewhere", testRepository: "someone/scratch" });
    const world = makeWorld();
    world.github.add(TAG);
    await tick(world);
    expect(world.github.requests).toEqual([]);
  });
});

describe("the team's pause", () => {
  test("stops the schedule, Check releases now and Sync, and leaves Remove working", async ({ mocks }) => {
    const world = makeWorld();
    const post = await posted(world);
    mocks.settings.update({ paused: "on" });
    world.github.add(TAG_2);
    const requests = world.github.requests.length;
    await tick(world);
    expect(world.github.requests).toHaveLength(requests);
    expect((await menu(world, ENDPOINTS.checkMenu)).showToast).toBe(PAUSED);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG_2 })).showToast).toBe(PAUSED);
    expect(world.reddit.own()).toHaveLength(1);
    expect((await menu(world, ENDPOINTS.removeForm, { tag: TAG })).showToast).toContain("Removed the post");
    expect(post.removed).toBe(true);
  });

  inTestSubreddit("is the word on, in any case, and holds in the test subreddit too", async ({ mocks }) => {
    mocks.settings.update({ paused: " ON " });
    const world = makeWorld("someone/scratch");
    world.github.add("autogpt-platform-v9.9.1");
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    mocks.settings.update({ paused: "off" });
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
  });
});

describe("post flair", () => {
  test("a missing one is told to modmail once, apart from any post, and again only after it has existed", async () => {
    const world = makeWorld();
    const missing = () => world.reddit.notes.filter((note) => note.subject === 'Release posts have no "Release" flair');
    world.reddit.postFlairs = [];
    const post = await posted(world, TAG);
    await posted(world, TAG_2);
    expect(post.flairId).toBeUndefined();
    expect(missing()).toHaveLength(1);
    expect(world.reddit.notes).toHaveLength(1);
    world.reddit.postFlairs = [{ id: "flair-release", text: "Release" }];
    await posted(world, "autogpt-platform-beta-v0.12.7");
    world.reddit.postFlairs = [];
    await posted(world, "autogpt-platform-beta-v0.12.8");
    expect(missing()).toHaveLength(2);
  });
});

describe("GitHub", () => {
  test("gets one request a run, to api.github.com, with no token", async () => {
    const world = makeWorld();
    world.github.add(TAG);
    await tick(world);
    await tick(world);
    expect(world.github.requests).toHaveLength(2);
    for (const request of world.github.requests) {
      expect(request.url).toBe("https://api.github.com/repos/Significant-Gravitas/AutoGPT/releases?per_page=30");
      expect(Object.keys(request.headers).map((key) => key.toLowerCase())).not.toContain("authorization");
      expect(request.headers["User-Agent"]).toBe("autogpt-reddit-app");
    }
  });

  test("gets the team's token when one is set, and the read is made without it when GitHub rejects it", async ({ mocks }) => {
    mocks.settings.update({ githubToken: "token-from-the-team" });
    const world = makeWorld();
    world.github.add(TAG);
    await tick(world);
    expect(world.github.requests[0].headers.Authorization).toBe("Bearer token-from-the-team");

    world.github.rejectTokens = true;
    world.github.release(TAG).body = highlightsNotes("**Changed.** Text.");
    await tick(world);
    expect(world.github.requests.map((request) => "Authorization" in request.headers)).toEqual([true, true, false]);
    expect(world.reddit.own()[0].body).toContain("**Changed.**");
  });
});

describe("the menu items", () => {
  test("are for moderators who can manage posts; the server checks", async () => {
    const world = makeWorld();
    world.reddit.moderators.clear();
    world.github.add(TAG, { hoursAgo: 48 });
    for (const path of [ENDPOINTS.syncMenu, ENDPOINTS.removeMenu, ENDPOINTS.checkMenu, ENDPOINTS.syncForm, ENDPOINTS.removeForm]) {
      const reply = await menu(world, path, { tag: TAG });
      expect(reply, path).toEqual({ showToast: "Only moderators who can manage posts can do this." });
    }
    expect(world.reddit.own()).toEqual([]);
    expect(world.github.requests).toEqual([]);
  });

  test("open a form that takes a tag", async () => {
    const world = makeWorld();
    const sync = await menu(world, ENDPOINTS.syncMenu);
    expect(sync.showForm).toMatchObject({ name: "syncRelease", form: { fields: [{ name: "tag", type: "string", required: true }] } });
    const remove = await menu(world, ENDPOINTS.removeMenu);
    expect(remove.showForm).toMatchObject({ name: "removeRelease" });
  });

  test("refuse a tag that isn't a platform release's", async () => {
    const world = makeWorld();
    for (const tag of ["", "v0.12.5", "local-executor-v1.0.0", "autogpt-platform-beta-v0.12"]) {
      expect((await menu(world, ENDPOINTS.syncForm, { tag })).showToast, tag).toBe(
        "That isn't a platform release tag, such as autogpt-platform-beta-v0.12.5.",
      );
    }
    expect(world.github.requests).toEqual([]);
  });

  test("sync says when a release isn't published or has no highlights, and removes a post whose release went", async () => {
    const world = makeWorld();
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "AutoGPT Platform v0.12.5 isn't published on GitHub, so there's nothing to post.",
    );
    world.github.add(TAG, { notes: NO_HIGHLIGHTS });
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "The notes for AutoGPT Platform v0.12.5 have no usable Highlights section, so nothing was posted.",
    );
    world.github.release(TAG).body = NOTES;
    await tick(world);
    const [post] = world.reddit.own();
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "The post for AutoGPT Platform v0.12.5 already matches the notes.",
    );
    world.github.remove(TAG);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "AutoGPT Platform v0.12.5 isn't published on GitHub, so its post was removed.",
    );
    expect(post.removed).toBe(true);
    expect((await record())?.status).toBe("gone");
  });

  test("Check releases now runs the check and says what it did", async () => {
    const world = makeWorld();
    world.github.add(TAG);
    expect((await menu(world, ENDPOINTS.checkMenu)).showToast).toBe("Posted AutoGPT Platform v0.12.5.");
    expect((await menu(world, ENDPOINTS.checkMenu)).showToast).toBe("Nothing to do: the release posts match their notes.");
  });

  test("remove says when there's no post", async () => {
    const world = makeWorld();
    expect((await menu(world, ENDPOINTS.removeForm, { tag: TAG })).showToast).toBe("No post is recorded for AutoGPT Platform v0.12.5.");
  });
});

describe("the watch", () => {
  test("stops reading a post 14 days after it went up", async () => {
    const world = makeWorld();
    await posted(world);
    const reads = world.reddit.count("readPost");
    await tick(world);
    expect(world.reddit.count("readPost")).toBe(reads + 1);
    world.clock.now += 14 * DAY;
    await tick(world);
    expect(world.reddit.count("readPost")).toBe(reads + 1);
  });
});
