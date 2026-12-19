import { createDevvitTest } from "@devvit/test/server/vitest";
import { describe, expect } from "vitest";
import { DAY, HOUR } from "../../src/env";
import { titleOf } from "../../src/releases/render";
import { PAUSED } from "../../src/releases/run";
import { readCrossposts } from "../../src/releases/store";
import { ENDPOINTS } from "../../src/router";
import { TAG, makeWorld, menu, tick, type FakePost, type World } from "../world";

// An install outside r/AutoGPT, with posting on. It crossposts the app
// account's release posts from r/AutoGPT, and never reads GitHub.
const test = createDevvitTest({ subredditName: "OtherSub", subredditId: "t5_othersub", settings: { releasesAutoPost: true } });
const TAG_2 = "autogpt-platform-beta-v0.12.6";

// The app's release post in r/AutoGPT, as r/AutoGPT's install made it.
async function homePost(world: World, tag = TAG, hoursAgo = 1): Promise<FakePost> {
  const post = world.reddit.post(await world.reddit.submit("AutoGPT", titleOf(tag), "The highlights."));
  post.createdAt = world.clock.now - hoursAgo * HOUR;
  return post;
}

function crossposts(world: World): FakePost[] {
  return world.reddit.own().filter((post) => post.crosspostOf);
}

function subjects(world: World): string[] {
  return world.reddit.notes.map((note) => note.subject);
}

async function status(original: FakePost): Promise<string | undefined> {
  return (await readCrossposts()).get(original.id)?.status;
}

describe("a release post in r/AutoGPT", () => {
  test("is crossposted within 15 minutes, with the flair, and nothing is read from GitHub", async () => {
    const world = makeWorld();
    const original = await homePost(world, TAG, 23);
    await tick(world);
    const [crosspost] = crossposts(world);
    expect(crosspost).toMatchObject({
      subredditName: "OtherSub",
      title: "AutoGPT Platform v0.12.5 is out",
      crosspostOf: original.id,
      flairId: "flair-release",
      removed: false,
    });
    expect(world.reddit.userFlair.get("autogpt-official-bot")).toBe("flair-bot");
    expect(world.reddit.highlights).toEqual([]);
    expect(world.reddit.notes).toEqual([]);
    expect(world.github.requests).toEqual([]);
    expect(await status(original)).toBe("posted");

    await tick(world);
    expect(crossposts(world)).toHaveLength(1);
  });

  test("isn't crossposted when over 24 hours old or removed, and other posts never are", async () => {
    const world = makeWorld();
    await homePost(world, TAG, 25);
    (await homePost(world, TAG_2)).removed = true;
    await world.reddit.submit("SomewhereElse", titleOf("autogpt-platform-beta-v0.12.7"), "Text.");
    await world.reddit.submit("AutoGPT", "Start here", "Text.");
    await tick(world);
    expect(crossposts(world)).toEqual([]);
    expect(world.reddit.notes).toEqual([]);
  });

  test("goes out oldest first", async () => {
    const world = makeWorld();
    const older = await homePost(world, TAG, 3);
    const newer = await homePost(world, TAG_2, 2);
    await tick(world);
    expect(crossposts(world).map((post) => post.crosspostOf)).toEqual([older.id, newer.id]);
  });

  test("already crossposted here is taken over, as after a reinstall wiped the records", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    const id = await world.reddit.crosspost("OtherSub", original.id, original.title);
    await tick(world);
    expect(crossposts(world).map((post) => post.id)).toEqual([id]);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ crosspost: id, status: "posted" });
  });
});

describe("a crosspost", () => {
  test("comes down while r/AutoGPT's post is removed, and goes back up when it returns", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    await tick(world);
    const [crosspost] = crossposts(world);

    original.removed = true;
    await tick(world);
    expect(crosspost).toMatchObject({ removed: true, removedBy: "moderator" });
    expect(await status(original)).toBe("hidden");

    original.removed = false;
    await tick(world);
    expect(crosspost.removed).toBe(false);
    expect(await status(original)).toBe("posted");
    expect(world.reddit.notes).toEqual([]);
  });

  test("removed by someone here stays removed, whatever r/AutoGPT's post does", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    await tick(world);
    const [crosspost] = crossposts(world);
    Object.assign(crosspost, { removed: true, removedBy: "moderator" });

    original.removed = true;
    await tick(world);
    original.removed = false;
    await tick(world);
    expect(crosspost.removed).toBe(true);
    expect(world.reddit.count("approve")).toBe(0);
    expect(await status(original)).toBe("removed");
  });

  test("is left alone 14 days after it went up", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    await tick(world);
    const [crosspost] = crossposts(world);
    world.clock.now += 14 * DAY;
    original.removed = true;
    const reads = world.reddit.count("readPost");
    await tick(world);
    expect(crosspost.removed).toBe(false);
    expect(world.reddit.count("readPost")).toBe(reads);
  });

  test("held by Reddit's filter is approved once", async () => {
    const world = makeWorld();
    await homePost(world);
    world.reddit.heldBy = "reddit";
    await tick(world);
    await tick(world);
    const [crosspost] = crossposts(world);
    expect(crosspost.removed).toBe(false);
    expect(world.reddit.count("approve")).toBe(1);
  });

  test("whose highlight or Bot flair fails stays up, and modmail hears what to set by hand", async ({ mocks }) => {
    mocks.settings.update({ releasesHighlightDays: 7 });
    const world = makeWorld();
    world.reddit.failures.add("highlight");
    world.reddit.failures.add("setUserFlair");
    await homePost(world);
    await tick(world);
    const [crosspost] = crossposts(world);
    expect(crosspost.removed).toBe(false);
    expect(subjects(world)).toEqual(["Finish the release post for AutoGPT Platform v0.12.5 by hand"]);
    expect(world.reddit.notes[0]).toMatchObject({ subredditId: "t5_othersub" });
    expect(world.reddit.notes[0].body).toContain(`https://www.reddit.com/r/OtherSub/comments/${crosspost.id.slice(3)}/`);
    await tick(world);
    expect(world.reddit.notes).toHaveLength(1);
  });
});

describe("when Reddit refuses a crosspost", () => {
  test("modmail hears once, and the app keeps trying while the post is under 24 hours old", async () => {
    const world = makeWorld();
    world.reddit.failures.add("crosspost");
    await homePost(world, TAG);
    await homePost(world, TAG_2);
    await tick(world);
    await tick(world);
    expect(subjects(world)).toEqual(["Release posts can't be crossposted here"]);
    expect(world.reddit.notes[0].subredditId).toBe("t5_othersub");

    world.reddit.failures.delete("crosspost");
    await tick(world);
    expect(crossposts(world)).toHaveLength(2);
    expect(world.reddit.notes).toHaveLength(1);
  });
});

describe("highlights", () => {
  test("are off unless the moderators turn them on, and then move to the newest crosspost", async ({ mocks }) => {
    const world = makeWorld();
    await homePost(world, TAG, 3);
    await tick(world);
    expect(world.reddit.count("highlightedPostIds")).toBe(0);

    mocks.settings.update({ releasesHighlightDays: 7 });
    await homePost(world, TAG_2);
    await tick(world);
    const second = crossposts(world)[1];
    expect(world.reddit.highlights).toEqual([{ postId: second.id, until: new Date(world.clock.now + 7 * DAY) }]);

    await homePost(world, "autogpt-platform-beta-v0.12.7");
    await tick(world);
    const third = crossposts(world)[2];
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([third.id]);
  });
});

describe("the menu items", () => {
  test("sync crossposts r/AutoGPT's post for a tag with no 24-hour limit; remove takes it down until a sync", async () => {
    const world = makeWorld();
    const original = await homePost(world, TAG, 48);
    await tick(world);
    expect(crossposts(world)).toEqual([]);

    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe("Crossposted AutoGPT Platform v0.12.5 from r/AutoGPT.");
    const [crosspost] = crossposts(world);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe("AutoGPT Platform v0.12.5 is already crossposted here.");

    expect((await menu(world, ENDPOINTS.removeForm, { tag: TAG })).showToast).toBe(
      "Removed the crosspost of AutoGPT Platform v0.12.5. Sync a release post puts it back.",
    );
    expect(crosspost.removed).toBe(true);
    original.removed = true;
    await tick(world);
    original.removed = false;
    await tick(world);
    expect(crosspost.removed).toBe(true);

    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe("Put the crosspost of AutoGPT Platform v0.12.5 back.");
    expect(crosspost.removed).toBe(false);
    expect(crossposts(world)).toHaveLength(1);
    expect(world.github.requests).toEqual([]);
  });

  test("sync says when r/AutoGPT has no post for the tag or it is removed; remove says when there's no crosspost", async () => {
    const world = makeWorld();
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "r/AutoGPT has no post for AutoGPT Platform v0.12.5 yet, so there's nothing to crosspost.",
    );
    (await homePost(world)).removed = true;
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "r/AutoGPT's post for AutoGPT Platform v0.12.5 is removed, so there's nothing to crosspost.",
    );
    expect((await menu(world, ENDPOINTS.removeForm, { tag: TAG })).showToast).toBe(
      "No crosspost of AutoGPT Platform v0.12.5 is recorded here.",
    );
  });

  test("Check releases now crossposts and says what it did", async () => {
    const world = makeWorld();
    await homePost(world);
    expect((await menu(world, ENDPOINTS.checkMenu)).showToast).toBe("Crossposted AutoGPT Platform v0.12.5 from r/AutoGPT.");
    expect((await menu(world, ENDPOINTS.checkMenu)).showToast).toBe("Nothing to do: the crossposts match r/AutoGPT's posts.");
  });
});

describe("settings", () => {
  test("posting off crossposts nothing, and a moderator's sync still does", async ({ mocks }) => {
    mocks.settings.update({ releasesAutoPost: false });
    const world = makeWorld();
    await homePost(world);
    await tick(world);
    expect(crossposts(world)).toEqual([]);
    expect(world.reddit.calls).toEqual(["submit"]);
    await menu(world, ENDPOINTS.syncForm, { tag: TAG });
    expect(crossposts(world)).toHaveLength(1);
  });

  test("the team's pause stops crossposts and Sync, and leaves Remove working", async ({ mocks }) => {
    const world = makeWorld();
    await homePost(world);
    await tick(world);
    const [crosspost] = crossposts(world);
    mocks.settings.update({ paused: "on" });
    await homePost(world, TAG_2);
    await tick(world);
    expect(crossposts(world)).toHaveLength(1);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG_2 })).showToast).toBe(PAUSED);
    expect((await menu(world, ENDPOINTS.removeForm, { tag: TAG })).showToast).toContain("Removed the crosspost");
    expect(crosspost.removed).toBe(true);
  });

  test("the test settings for another subreddit leave this one crossposting", async ({ mocks }) => {
    mocks.settings.update({ testSubreddit: "elsewhere", testRepository: "someone/scratch" });
    const world = makeWorld();
    await homePost(world);
    await tick(world);
    expect(crossposts(world)).toHaveLength(1);
    expect(world.github.requests).toEqual([]);
  });
});
