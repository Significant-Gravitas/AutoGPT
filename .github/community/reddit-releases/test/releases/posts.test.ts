import { redis } from "@devvit/web/server";
import { createDevvitTest } from "@devvit/test/server/vitest";
import { describe, expect } from "vitest";
import { DAY } from "../../src/env";
import { readRecords, saveRecord, type ReleaseRecord } from "../../src/releases/store";
import { ENDPOINTS } from "../../src/router";
import { NOTES, TAG, highlightsNotes, makeWorld, menu, tick, type World } from "../world";

const test = createDevvitTest({ settings: { releasesAutoPost: true } });
const inAutoGPT = createDevvitTest({ subredditName: "AutoGPT", subredditId: "t5_autogpt", settings: { releasesAutoPost: true } });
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
    expect(world.reddit.userFlair.get("autogpt-releases")).toBe("flair-bot");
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
    expect(post).toMatchObject({ removed: true, removedBy: "moderator" });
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

describe("when something goes wrong", () => {
  test("GitHub refusing skips the run, and modmail hears only after 6 hours without a read that worked", async () => {
    const world = makeWorld();
    world.github.add(TAG, { notes: NO_HIGHLIGHTS });
    await tick(world);
    const calls = world.reddit.calls.length;
    world.github.failing = 403;
    for (let i = 0; i < 23; i++) await tick(world);
    expect(world.reddit.calls).toHaveLength(calls);

    await tick(world); // 6 hours since the last read that worked
    expect(subjects(world)).toEqual(["Release posts are paused: the app can't read GitHub"]);
    for (let i = 0; i < 8; i++) await tick(world);
    expect(world.reddit.notes).toHaveLength(1);

    world.github.failing = null;
    await tick(world);
    world.github.failing = "timeout";
    for (let i = 0; i < 23; i++) await tick(world);
    expect(world.reddit.notes).toHaveLength(1);
    await tick(world);
    expect(world.reddit.notes).toHaveLength(2);
  });

  test("GitHub refusing from the first run starts the 6 hours there", async () => {
    const world = makeWorld();
    world.github.failing = 429;
    for (let i = 0; i < 24; i++) await tick(world);
    expect(world.reddit.notes).toEqual([]);
    await tick(world);
    expect(world.reddit.notes).toHaveLength(1);
  });

  test("a post held by Reddit's filter is approved once, and a removal after that is reported", async () => {
    const world = makeWorld();
    world.reddit.heldBy = "reddit";
    const post = await posted(world);
    expect(post.removed).toBe(false);
    expect((await record())?.approved).toBe(true);
    expect(world.reddit.notes).toEqual([]);

    Object.assign(post, { removed: true, removedBy: "automod_filtered" });
    await tick(world);
    expect(post.removed).toBe(true);
    expect((await record())?.status).toBe("removed");
    expect(subjects(world)).toEqual(["The release post for AutoGPT Platform v0.12.5 was removed"]);
    await tick(world);
    expect(world.reddit.notes).toHaveLength(1);
  });

  test("a post a moderator or Reddit removes is left removed and reported, and a sync puts it back", async () => {
    for (const removedBy of ["moderator", "anti_evil_ops"]) {
      const world = makeWorld();
      const post = await posted(world);
      Object.assign(post, { removed: true, removedBy });
      world.github.release(TAG).body = highlightsNotes("**Changed.** Text.");
      await tick(world);
      expect(post, removedBy).toMatchObject({ removed: true, edits: 0 });
      expect(world.reddit.count("approve"), removedBy).toBe(0);
      expect(subjects(world), removedBy).toEqual(["The release post for AutoGPT Platform v0.12.5 was removed"]);
      expect(world.reddit.notes[0].body).toContain(`with the tag \`${TAG}\``);

      await menu(world, ENDPOINTS.syncForm, { tag: TAG });
      expect(post, removedBy).toMatchObject({ removed: false, edits: 1 });
      expect((await record())?.status).toBe("posted");
      await redis.del("releases:records");
    }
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
      approved: false,
    });
    await tick(world);
    expect(world.reddit.count("submit")).toBe(0);
    expect((await record())?.status).toBe("unknown");
    expect(subjects(world)).toEqual(["Check the release post for AutoGPT Platform v0.12.5"]);
  });

  test("a missing flair, a failed highlight and a failed Bot flair keep the post and say what to set by hand", async () => {
    const world = makeWorld();
    world.reddit.postFlairs = [];
    world.reddit.failures.add("highlight");
    world.reddit.failures.add("setUserFlair");
    const post = await posted(world);
    expect(post.flairId).toBeUndefined();
    expect(post.removed).toBe(false);
    expect(subjects(world)).toEqual(["Finish the release post for AutoGPT Platform v0.12.5 by hand"]);
    const { body } = world.reddit.notes[0];
    expect(body).toContain('no post flair called "Release"');
    expect(body).toContain("Highlighting the post failed");
    expect(body).toContain('"Bot" user flair failed');
    expect(body).toContain(`https://www.reddit.com/r/testsub/comments/${post.id.slice(3)}/`);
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
    world.github.add(TAG, { notes: highlightsNotes("**MARKER-TEXT.** From the notes.") });
    await tick(world);
    expect(world.reddit.notes).toHaveLength(1);
    expect(JSON.stringify(world.reddit.notes)).not.toContain("MARKER-TEXT");
  });
});

describe("no double posts", () => {
  test("a post already up with the same title is taken over, as after a reinstall wiped the records", async () => {
    const world = makeWorld();
    const id = await world.reddit.submit("testsub", "AutoGPT Platform v0.12.5 is out", "old body");
    world.github.add(TAG);
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
    expect(world.reddit.post(id).body).toContain("Faster sign-up");
    expect(await record()).toMatchObject({ status: "posted", postId: id, highlighted: false });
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

  test("are off at 0 days", async ({ mocks }) => {
    mocks.settings.update({ releasesHighlightDays: 0 });
    const world = makeWorld();
    await posted(world);
    expect(world.reddit.count("highlight")).toBe(0);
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

  test("the footer and flair come from the moderators' settings", async ({ mocks }) => {
    mocks.settings.update({ releasesFooter: "Ask in [our thread](https://agpt.co/?from=r-{subreddit}).", releasesFlair: "release" });
    const world = makeWorld();
    const post = await posted(world);
    expect(post.body).toContain("\n\nAsk in [our thread](https://agpt.co/?from=r-testsub).\n\n");
    expect(post.flairId).toBe("flair-release");
  });

  test("in the test subreddit the app reads the scratch repository and posts without the switch", async ({ mocks }) => {
    mocks.settings.update({ releasesAutoPost: false, testSubreddit: "r/TestSub", releasesTestRepository: "someone/scratch" });
    const world = makeWorld("someone/scratch");
    const post = await posted(world, "autogpt-platform-v9.9.1");
    expect(post.body).toContain("(https://github.com/someone/scratch/releases/tag/autogpt-platform-v9.9.1)");
    expect(world.github.requests.every((request) => request.url.includes("/repos/someone/scratch/"))).toBe(true);
  });

  test("anywhere else the test settings change nothing", async ({ mocks }) => {
    mocks.settings.update({ releasesAutoPost: false, testSubreddit: "elsewhere", releasesTestRepository: "someone/scratch" });
    const world = makeWorld();
    world.github.add(TAG);
    await tick(world);
    expect(world.github.requests).toEqual([]);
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
      expect(request.headers["User-Agent"]).toBe("autogpt-reddit-releases");
    }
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

describe("any subreddit", () => {
  inAutoGPT("gets the default footer's link tagged with its own name, in lowercase, and the notes in its own modmail", async () => {
    const world = makeWorld();
    world.reddit.postFlairs = [];
    const post = await posted(world);
    expect(post.subredditName).toBe("AutoGPT");
    expect(post.body).toContain(
      "(https://agpt.co/?utm_source=reddit&utm_medium=social&utm_campaign=shipped&utm_content=r-autogpt)",
    );
    expect(world.reddit.notes.map((note) => note.subredditId)).toEqual(["t5_autogpt"]);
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
