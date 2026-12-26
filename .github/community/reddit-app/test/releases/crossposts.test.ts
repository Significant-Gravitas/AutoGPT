import { createDevvitTest } from "@devvit/test/server/vitest";
import { describe, expect, it } from "vitest";
import { DAY, HOUR } from "../../src/env";
import { isCrosspostRefusal } from "../../src/reddit";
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
    expect(crosspost).toMatchObject({ removed: true, removedBy: "author" });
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

  test("held by the filters is never approved by the app: modmail hears once, and it's highlighted once a moderator approves it", async ({
    mocks,
  }) => {
    mocks.settings.update({ releasesHighlightDays: 7 });
    const world = makeWorld();
    const original = await homePost(world);
    world.reddit.heldBy = "automod_filtered";
    await tick(world);
    await tick(world);
    const [crosspost] = crossposts(world);
    expect(crosspost.removed).toBe(true);
    expect(world.reddit.highlights).toEqual([]);
    expect(subjects(world)).toEqual(["The release post for AutoGPT Platform v0.12.5 is waiting for approval"]);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ status: "posted", held: true });

    // While it's held, r/AutoGPT's post going and coming back changes nothing.
    original.removed = true;
    await tick(world);
    original.removed = false;
    await tick(world);
    expect(crosspost.removed).toBe(true);

    // A moderator approves it.
    Object.assign(crosspost, { removed: false, removedBy: undefined });
    await tick(world);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([crosspost.id]);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ held: false, highlighted: true });
    expect(world.reddit.count("approve")).toBe(0);
    expect(world.reddit.notes).toHaveLength(1);
  });

  test("held by the filters isn't approved by a sync either", async () => {
    const world = makeWorld();
    await homePost(world);
    world.reddit.heldBy = "reddit";
    await tick(world);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "The crosspost of AutoGPT Platform v0.12.5 is waiting for a moderator to approve it in the mod queue.",
    );
    expect(world.reddit.count("approve")).toBe(0);
  });

  test("held by the filters and then removed by a moderator here stays removed, and isn't read again", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    world.reddit.heldBy = "automod_filtered";
    await tick(world);
    const [crosspost] = crossposts(world);
    crosspost.removedBy = "moderator";
    await tick(world);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ status: "removed", held: false });

    const reads = world.reddit.count("readPost");
    await tick(world);
    expect(world.reddit.count("readPost")).toBe(reads);
    expect(world.reddit.count("approve")).toBe(0);
  });

  test("taken by the filters after it went up, then removed with the menu, isn't approved by a sync", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    await tick(world);
    const [crosspost] = crossposts(world);
    Object.assign(crosspost, { removed: true, removedBy: "automod_filtered" });
    expect((await menu(world, ENDPOINTS.removeForm, { tag: TAG })).showToast).toBe(
      "Removed the crosspost of AutoGPT Platform v0.12.5. Sync a release post puts it back.",
    );
    expect((await readCrossposts()).get(original.id)).toMatchObject({ status: "removed", held: true });

    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe(
      "The crosspost of AutoGPT Platform v0.12.5 is waiting for a moderator to approve it in the mod queue.",
    );
    expect(world.reddit.count("approve")).toBe(0);
  });

  test("taken down with r/AutoGPT's post, then removed again by a moderator here, stays down when that post returns", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    await tick(world);
    const [crosspost] = crossposts(world);
    original.removed = true;
    await tick(world);
    expect(await status(original)).toBe("hidden");

    crosspost.removedBy = "moderator";
    original.removed = false;
    await tick(world);
    expect(crosspost.removed).toBe(true);
    expect(world.reddit.count("approve")).toBe(0);
    expect(await status(original)).toBe("removed");
  });

  test("held by the filters when r/AutoGPT's post returns stays held, and modmail hears", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    await tick(world);
    const [crosspost] = crossposts(world);
    original.removed = true;
    await tick(world);
    crosspost.removedBy = "reddit";
    original.removed = false;
    await tick(world);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ status: "posted", held: true });
    expect(subjects(world)).toEqual(["The release post for AutoGPT Platform v0.12.5 is waiting for approval"]);

    // A moderator approves it.
    Object.assign(crosspost, { removed: false, removedBy: undefined });
    await tick(world);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ status: "posted", held: false });
    expect(world.reddit.count("approve")).toBe(0);
  });

  test("already here and held by the filters, as after a reinstall, is watched as held, and modmail hears", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    const id = await world.reddit.crosspost("OtherSub", original.id, original.title);
    Object.assign(world.reddit.post(id), { removed: true, removedBy: "automod_filtered" });
    await tick(world);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ crosspost: id, status: "posted", held: true });
    expect(subjects(world)).toEqual(["The release post for AutoGPT Platform v0.12.5 is waiting for approval"]);
  });

  test("already here, listed as held but approved by the time it's read, is taken over as up, and modmail hears nothing", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    const id = await world.reddit.crosspost("OtherSub", original.id, original.title);
    const crosspost = world.reddit.post(id);
    Object.assign(crosspost, { removed: true, removedBy: "automod_filtered" });
    world.reddit.afterOwnPosts = () => Object.assign(crosspost, { removed: false, removedBy: undefined });
    await tick(world);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ crosspost: id, status: "posted", held: false });
    expect(world.reddit.notes).toEqual([]);
  });

  test("held again when it comes back with r/AutoGPT's post, after a moderator approved the first hold, is noted again", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    world.reddit.heldBy = "automod_filtered";
    await tick(world);
    world.reddit.heldBy = null;
    const [crosspost] = crossposts(world);
    Object.assign(crosspost, { removed: false, removedBy: undefined });
    await tick(world);
    original.removed = true;
    await tick(world);
    crosspost.removedBy = "reddit";
    original.removed = false;
    await tick(world);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ status: "posted", held: true });
    expect(subjects(world)).toEqual([
      "The release post for AutoGPT Platform v0.12.5 is waiting for approval",
      "The release post for AutoGPT Platform v0.12.5 is waiting for approval",
    ]);
  });

  test("approved while r/AutoGPT's post is down, doesn't take the highlight from the last release's crosspost", async ({ mocks }) => {
    mocks.settings.update({ releasesHighlightDays: 7 });
    const world = makeWorld();
    await homePost(world, TAG, 3);
    await tick(world);
    const [first] = crossposts(world);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([first.id]);

    const newer = await homePost(world, TAG_2, 1);
    world.reddit.heldBy = "automod_filtered";
    await tick(world);
    world.reddit.heldBy = null;
    const second = crossposts(world)[1];
    newer.removed = true;
    Object.assign(second, { removed: false, removedBy: undefined });
    await tick(world);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([first.id]);
    expect(await status(newer)).toBe("hidden");
  });

  test("approved while r/AutoGPT's post is down, keeps its hold until it's taken down, so a failed hide is tried again", async ({ mocks }) => {
    mocks.settings.update({ releasesHighlightDays: 7 });
    const world = makeWorld();
    const original = await homePost(world);
    world.reddit.heldBy = "automod_filtered";
    await tick(world);
    world.reddit.heldBy = null;
    const [crosspost] = crossposts(world);
    original.removed = true;
    Object.assign(crosspost, { removed: false, removedBy: undefined });
    world.reddit.failures.add("remove");
    await tick(world);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ status: "posted", held: true });

    // r/AutoGPT's post is back before the next try: the crosspost gets its highlight.
    world.reddit.failures.delete("remove");
    original.removed = false;
    await tick(world);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([crosspost.id]);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ status: "posted", held: false, highlighted: true });
  });

  test("held, with a note that didn't go out, sends it on a later run, once", async () => {
    const world = makeWorld();
    await homePost(world);
    world.reddit.heldBy = "reddit";
    world.reddit.failures.add("sendModNote");
    await tick(world);
    expect(world.reddit.notes).toEqual([]);

    world.reddit.failures.delete("sendModNote");
    await tick(world);
    await tick(world);
    expect(subjects(world)).toEqual(["The release post for AutoGPT Platform v0.12.5 is waiting for approval"]);
  });

  test("held, then approved by a moderator, gets its highlight from a sync", async ({ mocks }) => {
    mocks.settings.update({ releasesHighlightDays: 7 });
    const world = makeWorld();
    const original = await homePost(world);
    world.reddit.heldBy = "automod_filtered";
    await tick(world);
    const [crosspost] = crossposts(world);
    Object.assign(crosspost, { removed: false, removedBy: undefined });
    await menu(world, ENDPOINTS.syncForm, { tag: TAG });
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([crosspost.id]);
    expect((await readCrossposts()).get(original.id)).toMatchObject({ held: false, highlighted: true });
    expect(world.reddit.count("approve")).toBe(0);
  });

  test("taken down with r/AutoGPT's post stays down if Reddit removes it meanwhile", async () => {
    const world = makeWorld();
    const original = await homePost(world);
    await tick(world);
    const [crosspost] = crossposts(world);
    original.removed = true;
    await tick(world);
    expect(await status(original)).toBe("hidden");

    crosspost.removedBy = "anti_evil_ops";
    original.removed = false;
    await tick(world);
    expect(crosspost.removed).toBe(true);
    expect(world.reddit.count("approve")).toBe(0);
    expect(await status(original)).toBe("removed");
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

describe("when a crosspost fails", () => {
  test("Reddit refusing it tells modmail once, and the app keeps trying while the post is under 24 hours old", async () => {
    const world = makeWorld();
    world.reddit.failures.add("crosspost-refused");
    await homePost(world, TAG);
    await homePost(world, TAG_2);
    await tick(world);
    await tick(world);
    expect(subjects(world)).toEqual(["Release posts can't be crossposted here"]);
    expect(world.reddit.notes[0].subredditId).toBe("t5_othersub");

    world.reddit.failures.delete("crosspost-refused");
    await tick(world);
    expect(crossposts(world)).toHaveLength(2);
    expect(world.reddit.notes).toHaveLength(1);
  });

  test("any other failure goes to the log only, and the next run tries again", async () => {
    const world = makeWorld();
    world.reddit.failures.add("crosspost");
    await homePost(world);
    expect((await menu(world, ENDPOINTS.checkMenu)).showToast).toBe(
      "Crossposting AutoGPT Platform v0.12.5 failed. The app tries again on its next run.",
    );
    expect(world.reddit.notes).toEqual([]);

    world.reddit.failures.delete("crosspost");
    await tick(world);
    expect(crossposts(world)).toHaveLength(1);
  });

  it("counts as Reddit refusing only when Reddit's messages name crossposts", () => {
    expect(isCrosspostRefusal("post submission failed: crossposts aren't allowed here")).toBe(true);
    expect(isCrosspostRefusal("post t3_abc submission failed: NO_CROSSPOSTS")).toBe(true);
    for (const message of ["post submission failed: RATELIMIT", "fetch failed", "crosspost failed", "Error: crosspost timed out"]) {
      expect(isCrosspostRefusal(message), message).toBe(false);
    }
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

  test("stay on the newest release's crosspost when an older one is synced", async ({ mocks }) => {
    mocks.settings.update({ releasesHighlightDays: 7 });
    const world = makeWorld();
    await homePost(world, "autogpt-platform-beta-v0.12.4", 48);
    await homePost(world, TAG);
    await tick(world);
    const [newest] = crossposts(world);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: "autogpt-platform-beta-v0.12.4" })).showToast).toBe(
      "Crossposted AutoGPT Platform v0.12.4 from r/AutoGPT.",
    );
    expect(crossposts(world)).toHaveLength(2);
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([newest.id]);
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
