import { redis } from "@devvit/web/server";
import { createDevvitTest } from "@devvit/test/server/vitest";
import { describe, expect, onTestFinished, vi } from "vitest";
import { DAY, HOUR, MINUTE } from "../../src/env";
import { forgetReads, postedByItself, readRecords, saveRecord, type ReleaseRecord } from "../../src/releases/store";
import { ENDPOINTS } from "../../src/router";
import {
  ACTIONS_BOT,
  MESSAGE_ID,
  NOTES,
  PINGED,
  TAG,
  UNPINGED,
  highlightsNotes,
  json,
  makeWorld,
  menu,
  tick,
  type FakeDeployment,
  type FakeStatus,
  type World,
} from "../world";

// r/AutoGPT's install with the settings it uses, and the default for which
// releases post by themselves: those AutoGPT's Discord announcement pinged
// for. The fake GitHub holds the Discord job's ping records as
// release_discord_post.py writes them.
const test = createDevvitTest({
  subredditName: "AutoGPT",
  subredditId: "t5_autogpt",
  settings: { releasesAutoPost: true, releasesHighlightDays: 14 },
});
// Devvit's private test subreddit, in test mode, with the same default.
const inTestSubreddit = createDevvitTest({
  subredditName: "TestSub",
  subredditId: "t5_testsub",
  settings: { testSubreddit: "r/testsub", testRepository: "someone/scratch" },
});
const TAG_2 = "autogpt-platform-beta-v0.12.6";
const TAG_3 = "autogpt-platform-beta-v0.12.7";
const NO_HIGHLIGHTS = "## 🔥 What's New?\n\n- **#3** - Fix a typo\n";
const API = "https://api.github.com/repos/Significant-Gravitas/AutoGPT";
const RELEASES = `${API}/releases?per_page=30`;
const UNCONFIRMED = "Check whether AutoGPT Platform v0.12.5 should be posted";
const MISSED = "AutoGPT Platform v0.12.5 wasn't posted";

// A world whose runs fall when the schedule's do, at 7, 22, 37 and 52
// minutes past the hour: its first is at 12:07.
function onSchedule(repository?: string): World {
  const world = makeWorld(repository);
  world.clock.now = Date.parse("2026-12-19T11:52:00Z");
  return world;
}

// The read of a tag's ping records.
function recordsOf(tag = TAG, api = API): string {
  return `${api}/deployments?ref=${tag}&task=discord-release-ping&environment=discord-announcements-record&per_page=100`;
}

function statusesOf(ping: FakeDeployment, api = API): string {
  return `${api}/deployments/${String(ping.id)}/statuses?per_page=100`;
}

// The times of the runs, as hh:mm, that read a tag's ping records, or that
// made another read `read` picks out.
async function runsThatRead(world: World, runs: number, read = (url: string) => url.includes("/deployments?")): Promise<string[]> {
  const times: string[] = [];
  for (let i = 0; i < runs; i++) {
    const before = urls(world).filter(read).length;
    await tick(world);
    if (urls(world).filter(read).length > before) times.push(new Date(world.clock.now).toISOString().slice(11, 16));
  }
  return times;
}

// The reads of ping records and statuses since the `from`th request.
function pingReads(world: World, from = 0): string[] {
  return urls(world)
    .slice(from)
    .filter((url) => url.includes("/deployments"));
}

// The time, as hh:mm, of the run that made the first post, within `runs` runs.
async function firstPostAt(world: World, runs: number): Promise<string | null> {
  for (let i = 0; i < runs; i++) {
    await tick(world);
    if (world.reddit.own().length) return new Date(world.clock.now).toISOString().slice(11, 16);
  }
  return null;
}

function urls(world: World): string[] {
  return world.github.requests.map((request) => request.url);
}

function pageReads(world: World): number {
  return urls(world).filter((url) => url.includes("/deployments?")).length;
}

function statusReads(world: World): string[] {
  return urls(world).filter((url) => url.includes("/statuses"));
}

function subjects(world: World): string[] {
  return world.reddit.notes.map((note) => note.subject);
}

async function record(tag = TAG): Promise<ReleaseRecord | undefined> {
  return (await readRecords()).get(tag);
}

function madeAt(ping: FakeDeployment): number {
  return Date.parse(String(ping.created_at));
}

// Each case of a loop starts from an empty install.
async function clean(): Promise<void> {
  for (const key of [
    "releases:records",
    "releases:posted-by-itself",
    "releases:ping-reads-stopped-at",
    "releases:bot-flair-set",
    "releases:github:reads",
    "releases:github:refused",
    "releases:github:wait-until",
    "releases:github:last-read",
    "releases:github:failing-since",
    "releases:github:pauses",
  ]) {
    await redis.del(key);
  }
}

describe("which releases post by themselves", () => {
  test("by default, a release posts at the app's next run after AutoGPT's Discord announcement pinged for it", async () => {
    const world = onSchedule();
    world.github.add(TAG);
    await tick(world);
    expect(world.reddit.own()).toEqual([]);

    world.github.ping(TAG);
    expect((await menu(world, ENDPOINTS.checkMenu)).showToast).toBe("Posted AutoGPT Platform v0.12.5.");
    const [post] = world.reddit.own();
    expect(post).toMatchObject({ title: "AutoGPT Platform v0.12.5 is out", flairId: "flair-release", removed: false });
    expect(post.body).toContain("- **Faster sign-up.** Fewer steps. (#1)");
    expect(world.reddit.highlights.map((item) => item.postId)).toEqual([post.id]);
    expect(await record()).toMatchObject({ status: "posted", postId: post.id });
    expect((await record())?.pings).toBeUndefined();
    expect(world.reddit.notes).toEqual([]);
  });

  test("by default, a release Discord didn't ping for doesn't post by itself and nobody is told; a sync posts it", async () => {
    const world = onSchedule();
    world.github.add(TAG);
    for (let i = 0; i < 9; i++) await tick(world, 6 * 60);
    expect(world.reddit.own()).toEqual([]);
    expect(world.reddit.notes).toEqual([]);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe("Posted AutoGPT Platform v0.12.5.");
  });

  test("no value, any other value and any other form of the setting mean those Discord pinged for", async ({ mocks }) => {
    const values: unknown[] = [undefined, "", "pinged", ["pinged"], "every ", " every", "Every", ["Every"], ["every", "pinged"], ["every", "every"], [], 1, true];
    for (const value of values) {
      const label = String(JSON.stringify(value));
      await clean();
      if (value === undefined) mocks.settings.remove("releasesByThemselves");
      else mocks.settings.update({ releasesByThemselves: value });
      const world = onSchedule();
      world.github.add(TAG);
      await tick(world);
      expect(world.reddit.own(), label).toEqual([]);
      expect(pageReads(world), label).toBe(1);
    }
  });

  test("only the exact value for every release, as Devvit gives it or alone, posts every release with highlights by itself", async ({ mocks }) => {
    for (const value of [["every"], "every"]) {
      await clean();
      mocks.settings.update({ releasesByThemselves: value });
      const world = onSchedule();
      world.github.add(TAG);
      await tick(world);
      expect(world.reddit.own(), JSON.stringify(value)).toHaveLength(1);
      expect(pageReads(world), JSON.stringify(value)).toBe(0);
    }
  });
});

describe("a ping record", () => {
  test("counts only as the Discord job makes it: one that differs in any of these doesn't", async () => {
    const cases: [string, boolean, (ping: FakeDeployment, world: World) => void][] = [
      ["as made", true, () => {}],
      ["with its payload as text", true, (ping) => (ping.payload = JSON.stringify(ping.payload))],
      ["with its time's zone as an offset", true, (ping) => (ping.created_at = String(ping.created_at).replace("Z", "+00:00"))],
      ["with no creator", false, (ping) => (ping.creator = null)],
      ["with its creator as text", false, (ping) => (ping.creator = ACTIONS_BOT.login)],
      ["by another login", false, (ping) => (ping.creator = { ...ACTIONS_BOT, login: "someone" })],
      ["by another account id", false, (ping) => (ping.creator = { ...ACTIONS_BOT, id: 41898283 })],
      ["with the account id as text", false, (ping) => (ping.creator = { ...ACTIONS_BOT, id: "41898282" })],
      ["by a user", false, (ping) => (ping.creator = { ...ACTIONS_BOT, type: "User" })],
      ["with an id of 0", false, (ping) => (ping.id = 0)],
      ["with its id as text", false, (ping) => (ping.id = String(ping.id))],
      ["with an id that isn't whole", false, (ping) => (ping.id = 3.5)],
      ["with an id past the safe integers", false, (ping) => (ping.id = 2 ** 53)],
      ["in the Discord job's test environment", false, (ping) => (ping.environment = "discord-announcements-test-record")],
      ["with the post records' task", false, (ping) => (ping.task = "discord-release-post")],
      ["on another tag", false, (ping) => (ping.ref = TAG_2)],
      ["with no tag", false, (ping) => delete ping.ref],
      ["with its time in another format", false, (ping) => (ping.created_at = new Date(madeAt(ping)).toUTCString())],
      ["made ahead of now", false, (ping, world) => (ping.created_at = new Date(world.clock.now + HOUR).toISOString())],
      ["with no payload", false, (ping) => (ping.payload = null)],
      ["with no release id", false, (ping) => (ping.payload = {})],
      ["with the release id as text", false, (ping, world) => (ping.payload = { release_id: String(world.github.release(TAG).id) })],
      ["for another release", false, (ping, world) => (ping.payload = { release_id: world.github.release(TAG).id + 1 })],
      ["with a payload in text that isn't an object", false, (ping, world) => (ping.payload = `[${world.github.release(TAG).id}]`)],
    ];
    for (const [label, counts, change] of cases) {
      await clean();
      const world = onSchedule();
      world.github.add(TAG);
      const ping = world.github.ping(TAG);
      const statuses = world.github.statuses.get(ping.id as number) ?? [];
      change(ping, world);
      // A GitHub that left its filters off, and answers for any record's statuses.
      world.github.respond = (url) => {
        if (url.pathname.endsWith("/deployments")) return json([ping]);
        if (url.pathname.endsWith("/statuses")) return json([...statuses].reverse());
        return null;
      };
      await tick(world);
      expect(world.reddit.own(), label).toHaveLength(counts ? 1 : 0);
    }
  });

  test("that doesn't count never stops the run: the release's other record still counts", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 2 });
    world.github.ping(TAG, [PINGED], { minutesAgo: 90 });
    world.github.ping(TAG, [PINGED], { minutesAgo: 60 }).payload = '{"release_id": ';
    world.github.ping(TAG, [PINGED], { minutesAgo: 30 }).creator = null;
    world.github.respond = (url) => (url.pathname.endsWith("/deployments") ? json([null, "a record", 7, ...[...world.github.deployments].reverse()]) : null);
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
  });

  test("has a status that counts only when the job's account wrote it in a known form, matched whole", async () => {
    const descriptions = [
      "v1 pinged 1234567890123456",
      "v1 pinged 123456789012345678901",
      `V1 pinged ${MESSAGE_ID}`,
      `v1 pinged ${MESSAGE_ID} `,
      ` v1 pinged ${MESSAGE_ID}`,
      `v1 pinged ${MESSAGE_ID}\n`,
      `v1  pinged ${MESSAGE_ID}`,
      `v1 pinged ${MESSAGE_ID} again`,
      `v1 pinged <@&${MESSAGE_ID}>`,
      `v2 pinged ${MESSAGE_ID}`,
      "v1 pinged",
      "v1 cleared",
      `v1 posted ${MESSAGE_ID} sha256:${"a".repeat(64)}`,
      "pinged",
    ];
    const cases: [string, boolean, (status: FakeStatus) => void][] = [
      ["as written", true, () => {}],
      ...descriptions.map((description): [string, boolean, (status: FakeStatus) => void] => [
        JSON.stringify(description),
        false,
        (status) => (status.description = description),
      ]),
      ["with no description", false, (status) => delete status.description],
      ["with no creator", false, (status) => (status.creator = null)],
      ["by another login", false, (status) => (status.creator = { ...ACTIONS_BOT, login: "someone" })],
      ["by another account id", false, (status) => (status.creator = { ...ACTIONS_BOT, id: 1 })],
      ["by a user", false, (status) => (status.creator = { ...ACTIONS_BOT, type: "User" })],
      ["with an id of 0", false, (status) => (status.id = 0)],
      ["with its id as text", false, (status) => (status.id = String(status.id))],
    ];
    for (const [label, counts, change] of cases) {
      await clean();
      const world = onSchedule();
      world.github.add(TAG);
      const ping = world.github.ping(TAG, []);
      change(world.github.status(ping, PINGED));
      await tick(world);
      expect(world.reddit.own(), label).toHaveLength(counts ? 1 : 0);
    }
  });

  test("has its newest known status decide: a newer status in another form, or by another account, is passed over", async () => {
    for (const newer of ["v1 cleared", "another"]) {
      await clean();
      const world = onSchedule();
      world.github.add(TAG);
      const ping = world.github.ping(TAG, [PINGED]);
      const status = world.github.status(ping, newer === "another" ? UNPINGED : newer);
      if (newer === "another") status.creator = { ...ACTIONS_BOT, login: "someone", id: 1, type: "User" };
      await tick(world);
      expect(world.reddit.own(), newer).toHaveLength(1);
    }
  });

  test("has its newest status by the highest id, whatever order GitHub lists them in", async () => {
    for (const oldestFirst of [false, true]) {
      for (const [history, posts] of [
        [[PINGED, UNPINGED], false],
        [[UNPINGED, PINGED], true],
      ] as const) {
        const label = `${history.join(", ")}, listed ${oldestFirst ? "oldest" : "newest"} first`;
        await clean();
        const world = onSchedule();
        world.github.statusesOldestFirst = oldestFirst;
        world.github.add(TAG);
        world.github.ping(TAG, [...history]);
        await tick(world);
        expect(world.reddit.own(), label).toHaveLength(posts ? 1 : 0);
      }
    }
  });

  test("leaves the app with its id, its time and the word pinged or unpinged, and nothing else of it is kept or logged", async () => {
    const world = onSchedule();
    const log = vi.spyOn(console, "log");
    onTestFinished(() => log.mockRestore());
    // The app posted by itself a moment ago, so a pinged release waits.
    await redis.set("releases:posted-by-itself", String(world.clock.now));
    world.github.add(TAG, { hoursAgo: 2 });
    const pinged = world.github.ping(TAG, [UNPINGED, PINGED], { minutesAgo: 90 });
    const unpinged = world.github.ping(TAG, [UNPINGED], { minutesAgo: 60 });
    world.github.ping(TAG, [PINGED], { minutesAgo: 30 }).creator = { ...ACTIONS_BOT, login: "someone-else", id: 1, type: "User" };
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect((await record())?.pings).toEqual({
      [String(pinged.id)]: { at: madeAt(pinged), state: "pinged" },
      [String(unpinged.id)]: { at: madeAt(unpinged), state: "unpinged" },
    });
    const kept = JSON.stringify(await redis.hGetAll("releases:records"));
    const logged = log.mock.calls.map((call) => call.join(" ")).join("\n");
    for (const text of [MESSAGE_ID, "Role ping", "github-actions", "someone-else", "release_id", "inactive", "actions/runs"]) {
      expect(kept, text).not.toContain(text);
      expect(logged, text).not.toContain(text);
    }
  });

  test("is read only at paths the app builds from the repository and the record's id, never at a URL in it", async () => {
    const world = onSchedule();
    world.github.add(TAG);
    const ping = world.github.ping(TAG);
    Object.assign(ping, {
      url: "https://api.github.com/repos/someone/elsewhere/deployments/1",
      statuses_url: "https://api.github.com/repos/someone/elsewhere/deployments/1/statuses",
    });
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
    expect(urls(world)).toEqual([RELEASES, recordsOf(), statusesOf(ping)]);
  });
});

describe("the windows", () => {
  test("a record counts when made in the 26 hours after the release was published, and not before them", async () => {
    const cases: [string, number, number, boolean][] = [
      // The release's age and the record's, in minutes.
      ["25 hours after", 25 * 60 + 30, 30, true],
      ["a minute before", 60, 61, false],
    ];
    for (const [label, released, made, counts] of cases) {
      await clean();
      const world = onSchedule();
      world.github.add(TAG, { hoursAgo: released / 60 });
      world.github.ping(TAG, [PINGED], { minutesAgo: made });
      await tick(world);
      expect(world.reddit.own(), label).toHaveLength(counts ? 1 : 0);
    }
  });

  test("what's kept of a record counts only when the record was made in the 26 hours after the release was published", async () => {
    const cases: [string, number, boolean][] = [
      ["25 hours and 55 minutes after", 25 * 60 + 55, true],
      ["26 hours and 5 minutes after", 26 * 60 + 5, false],
    ];
    for (const [label, after, counts] of cases) {
      await clean();
      const world = onSchedule();
      const release = world.github.add(TAG, { hoursAgo: 30 });
      const at = Date.parse(String(release.published_at)) + after * MINUTE;
      await saveRecord(TAG, {
        releaseId: release.id,
        createdAt: release.created_at,
        status: "seen",
        digest: "",
        missing: 0,
        highlighted: false,
        held: false,
        pings: { "3512000001": { at, state: "pinged" } },
      });
      await tick(world);
      expect(world.reddit.own(), label).toHaveLength(counts ? 1 : 0);
    }
  });

  test("a ping record over 24 hours old doesn't post the release: modmail hears once, and a sync posts it", async ({ mocks }) => {
    const world = onSchedule();
    mocks.settings.update({ releasesAutoPost: false });
    world.github.add(TAG);
    world.github.ping(TAG);
    for (let i = 0; i < 4; i++) await tick(world, 6 * 60);
    mocks.settings.update({ releasesAutoPost: true });
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect(subjects(world)).toEqual([MISSED]);
    expect(world.reddit.notes[0].body).toContain("AutoGPT's Discord announcement pinged for AutoGPT Platform v0.12.5");
    expect(world.reddit.notes[0].body).toContain(`with the tag \`${TAG}\``);

    await tick(world);
    expect(world.reddit.notes).toHaveLength(1);
    expect((await menu(world, ENDPOINTS.syncForm, { tag: TAG })).showToast).toBe("Posted AutoGPT Platform v0.12.5.");
  });

  test("a pause or posting turned off only delays a ping's post: back on inside the record's 24 hours, it posts", async ({ mocks }) => {
    for (const off of [{ paused: "on" }, { releasesAutoPost: false }]) {
      const label = JSON.stringify(off);
      await clean();
      mocks.settings.update(off);
      const world = onSchedule();
      world.github.add(TAG);
      world.github.ping(TAG);
      for (let i = 0; i < 4; i++) await tick(world, 5 * 60);
      expect(world.reddit.own(), label).toEqual([]);
      mocks.settings.update({ paused: "", releasesAutoPost: true });
      await tick(world);
      expect(world.reddit.own(), label).toHaveLength(1);
    }
  });

  test("a release published while GitHub reads failed has no catch-up: it posts only on a record read in its first 26 hours", async () => {
    const world = onSchedule();
    await tick(world);
    world.github.failing = 503;
    await tick(world);
    // The reads fail for a day, and the release comes out 15 minutes into it.
    world.clock.now += DAY + 30 * MINUTE;
    world.github.add(TAG, { hoursAgo: 24.25 });
    world.github.failing = null;
    await tick(world);
    expect(world.reddit.own()).toEqual([]);

    // A record made 2 hours after the release, read on the next run at :07.
    world.github.ping(TAG, [PINGED], { minutesAgo: 22.5 * 60 });
    await tick(world, 60);
    expect(world.reddit.own()).toHaveLength(1);
  });

  test("what the app keeps of a release's records is for that GitHub release: another under its tag starts again", async () => {
    for (const notes of [NOTES, highlightsNotes("**Other.** Text.")]) {
      const label = notes === NOTES ? "the same notes" : "other notes";
      await clean();
      const world = onSchedule();
      // The app posted by itself 23 hours ago, so the release waits an hour.
      await redis.set("releases:posted-by-itself", String(world.clock.now - 23 * HOUR));
      world.github.add(TAG, { hoursAgo: 2 });
      world.github.ping(TAG);
      await tick(world);
      expect(world.reddit.own(), label).toEqual([]);
      expect(Object.values((await record())?.pings ?? {}), label).toEqual([expect.objectContaining({ state: "pinged" })]);

      // The release is deleted, and another goes out under its tag, with a
      // publish time before the old release's record.
      world.github.remove(TAG);
      world.github.add(TAG, { hoursAgo: 3, notes });
      await tick(world, 60);
      expect(world.reddit.own(), label).toEqual([]);
    }
  });
});

describe("the floor", () => {
  test("no release posts by itself within 24 hours of the last: the newer one posts when that passes, while its record is under 24 hours old", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 2 });
    world.github.ping(TAG);
    await tick(world);
    const [first] = world.reddit.own();

    world.clock.now += HOUR;
    world.github.add(TAG_2, { hoursAgo: 0.5 });
    world.github.ping(TAG_2);
    world.clock.now += 15 * MINUTE;
    expect((await menu(world, ENDPOINTS.checkMenu)).showToast).toBe(
      "AutoGPT Platform v0.12.6 waits: the app posts at most one release by itself a day.",
    );
    expect(world.reddit.own()).toEqual([first]);

    await tick(world, 23 * 60);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.12.5 is out", "AutoGPT Platform v0.12.6 is out"]);
  });

  test("two pinged releases on one run: the older posts, and the newer, held past its record's 24 hours, is noted once", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 3 });
    world.github.add(TAG_2, { hoursAgo: 2 });
    world.github.ping(TAG);
    world.github.ping(TAG_2);
    await tick(world);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.12.5 is out"]);

    await tick(world, 24 * 60);
    expect(world.reddit.own()).toHaveLength(1);
    expect(subjects(world)).toEqual(["AutoGPT Platform v0.12.6 wasn't posted"]);
    await tick(world);
    expect(world.reddit.notes).toHaveLength(1);
  });

  test("a release the floor holds until its 48 hours pass isn't posted, and modmail hears once", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 24 });
    world.github.add(TAG_2, { hoursAgo: 1 });
    world.github.ping(TAG_2);
    await tick(world);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.12.6 is out"]);

    // The older release's record, made 25 hours after it came out.
    world.clock.now += 45 * MINUTE;
    world.github.ping(TAG, [PINGED], { minutesAgo: 0 });
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
    await tick(world, 23 * 60);
    expect(world.reddit.own()).toHaveLength(1);
    expect(subjects(world)).toEqual([MISSED]);
  });

  test("a post whose pending record can't be saved gives the day's slot back, so the next run posts", async () => {
    for (const earlier of [2 * DAY, null]) {
      const label = earlier === null ? "with no slot before" : "with a slot from 2 days before";
      await clean();
      const world = onSchedule();
      const slot = earlier === null ? null : String(world.clock.now - earlier);
      if (slot !== null) await redis.set("releases:posted-by-itself", slot);
      world.github.add(TAG);
      world.github.ping(TAG);
      // Only the save that marks the post pending fails.
      const hSet = redis.hSet.bind(redis);
      const failing = vi.spyOn(redis, "hSet").mockImplementation(async (key, fields) => {
        if (Object.values(fields).some((json) => json.includes('"status":"pending"'))) throw new Error("Redis didn't answer");
        return hSet(key, fields);
      });
      await tick(world);
      failing.mockRestore();
      expect(world.reddit.count("submit"), label).toBe(0);
      expect((await redis.get("releases:posted-by-itself")) ?? null, label).toBe(slot);

      await tick(world);
      expect(world.reddit.own(), label).toHaveLength(1);
    }
  });

  test("a post whose answer is lost still starts the day's limit, and isn't posted again", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 2 });
    world.github.ping(TAG);
    world.reddit.failures.add("submit-lost");
    await tick(world);
    world.reddit.failures.delete("submit-lost");
    expect(world.reddit.own()).toHaveLength(1);
    expect(await record()).toMatchObject({ status: "unknown" });
    expect(subjects(world)).toEqual(["Check the release post for AutoGPT Platform v0.12.5"]);

    // Another release, pinged within the day, waits.
    world.clock.now += 45 * MINUTE;
    world.github.add(TAG_2, { hoursAgo: 0.5 });
    world.github.ping(TAG_2);
    for (let i = 0; i < 4; i++) await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
  });

  test("a stored slot that isn't a time reads as none", async () => {
    for (const stored of ["not a time", "Infinity", "NaN"]) {
      await redis.set("releases:posted-by-itself", stored);
      expect(await postedByItself(), stored).toBeNull();
    }
  });

  test("a moderator's sync starts no floor", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 3 });
    await menu(world, ENDPOINTS.syncForm, { tag: TAG });
    world.github.add(TAG_2);
    world.github.ping(TAG_2);
    await tick(world);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.12.5 is out", "AutoGPT Platform v0.12.6 is out"]);
  });

  test("a post by itself while every release posted counts once the setting goes back", async ({ mocks }) => {
    mocks.settings.update({ releasesByThemselves: ["every"] });
    const world = onSchedule();
    world.github.add(TAG);
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);

    mocks.settings.update({ releasesByThemselves: ["pinged"] });
    world.github.add(TAG_2);
    world.github.ping(TAG_2);
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
  });
});

describe("the reads", () => {
  test("a release's ping records are read only while it has highlights and no post, and is under 29 hours old", async () => {
    const world = onSchedule();
    world.github.add(TAG, { notes: NO_HIGHLIGHTS });
    world.github.add(TAG_2, { hoursAgo: 29 });
    await tick(world);
    world.github.add(TAG_3);
    await menu(world, ENDPOINTS.syncForm, { tag: TAG_3 });
    await tick(world);
    expect(pageReads(world)).toBe(0);

    world.github.add("autogpt-platform-beta-v0.12.8");
    await tick(world);
    expect(pageReads(world)).toBe(1);
  });

  test("a release's records are read on every run for its first 2 hours, then on the run at :07, until 29 hours after it came out", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 0 });
    const hourly = Array.from({ length: 27 }, (_, hour) => `${String((14 + hour) % 24).padStart(2, "0")}:07`);
    expect(await runsThatRead(world, 4 * 29)).toEqual(["12:07", "12:22", "12:37", "12:52", "13:07", "13:22", "13:37", ...hourly]);
    expect(pageReads(world)).toBe(34);

    // None after, so a record made then comes to nothing.
    world.github.ping(TAG, [PINGED], { minutesAgo: 0 });
    expect(await runsThatRead(world, 8)).toEqual([]);
    expect(world.reddit.own()).toEqual([]);
    expect(world.reddit.notes).toEqual([]);
  });

  test("the run at :07 still reads when it starts late, up to :21, and a run at :22 doesn't", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 5 });
    const cases: [number, boolean][] = [
      [10, true],
      [21, true],
      [22, false],
    ];
    for (const [minute, reads] of cases) {
      world.clock.now = Date.parse(`2026-12-19T12:${minute}:00Z`);
      const before = pageReads(world);
      await tick(world, 0);
      expect(pageReads(world) > before, `:${minute}`).toBe(reads);
    }
  });

  test("four records first read at the release's 26 hours leave the oldest unread, and the next run at :07 reads it and posts", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 26 });
    // Made 25 hours after the release: the oldest says pinged, the three after it unpinged.
    const pinged = world.github.ping(TAG, [PINGED], { minutesAgo: 60 });
    world.github.ping(TAG, [UNPINGED], { minutesAgo: 59 });
    world.github.ping(TAG, [UNPINGED], { minutesAgo: 58 });
    world.github.ping(TAG, [UNPINGED], { minutesAgo: 57 });
    // 12:07, 26 hours and 15 minutes after the release: the records and the three newest statuses.
    await tick(world);
    expect(statusReads(world)).not.toContain(statusesOf(pinged));
    expect(world.reddit.own()).toEqual([]);

    // 13:07, past 27 hours.
    for (let i = 0; i < 4; i++) await tick(world);
    expect(statusReads(world).at(-1)).toBe(statusesOf(pinged));
    expect(world.reddit.own()).toHaveLength(1);
  });

  test("a record made at the end of the release's 26 hours is read on the run at :07 in the hour after, and posts it", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 26 });
    // Made 25 hours and 50 minutes after the release.
    world.github.ping(TAG, [PINGED], { minutesAgo: 10 });
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
  });

  test("a record that still has no known status 2 hours after it was made is kept as no known form, isn't read again and never counts as pinged", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 1 });
    const ping = world.github.ping(TAG, [], { minutesAgo: 0 });
    // Read on each run in the release's first 2 hours, then at :07: under 2 hours old at 13:07, and over at 14:07.
    expect(await runsThatRead(world, 4 * 4, (url) => url.includes("/statuses"))).toEqual(["12:07", "12:22", "12:37", "13:07", "14:07"]);
    expect((await record())?.pings).toEqual({ [String(ping.id)]: { at: madeAt(ping), state: "no known form" } });
    expect(world.reddit.own()).toEqual([]);
    expect(subjects(world)).toEqual([UNCONFIRMED]);
  });

  test("records kept as no known form leave the reads to the others, so the note can go", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 4 });
    const records = [180, 170, 160, 150].map((minutesAgo) => world.github.ping(TAG, [], { minutesAgo }));
    // 12:07: the 3 newest are read and kept; the oldest isn't read, so it holds the note back.
    await tick(world);
    expect(statusReads(world)).toEqual([records[3], records[2], records[1]].map((ping) => statusesOf(ping)));
    expect(world.reddit.notes).toEqual([]);

    // 13:07: only the oldest is read.
    await tick(world, 60);
    expect(statusReads(world).slice(3)).toEqual([statusesOf(records[0])]);
    expect(subjects(world)).toEqual([UNCONFIRMED]);
  });

  test("a record kept as no known form counts toward the note on the runs after, though it isn't read on them", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 4 });
    const older = world.github.ping(TAG, [UNPINGED], { minutesAgo: 180 });
    const stuck = world.github.ping(TAG, [], { minutesAgo: 150 });
    // 12:07: the stuck record is read and kept; the older one's read fails.
    world.github.respond = (url) => (url.pathname.includes(`/deployments/${String(older.id)}/`) ? json({ message: "Bad Gateway" }, 502) : null);
    await tick(world);
    expect(world.reddit.notes).toEqual([]);

    // 13:07: only the older one is read, and says unpinged.
    world.github.respond = null;
    await tick(world, 60);
    expect(statusReads(world).filter((url) => url === statusesOf(stuck))).toHaveLength(1);
    expect(subjects(world)).toEqual([UNCONFIRMED]);
  });

  test("the usual case takes two more reads, once: the release's records, then the record's statuses", async () => {
    const world = onSchedule();
    world.github.add(TAG);
    const ping = world.github.ping(TAG);
    await tick(world);
    expect(urls(world)).toEqual([RELEASES, recordsOf(), statusesOf(ping)]);
    expect(world.reddit.own()).toHaveLength(1);
    await tick(world);
    await tick(world);
    expect(urls(world).slice(3)).toEqual([RELEASES, RELEASES]);
  });

  test("a known status is kept by the record's id and not read again; a record with none is read on each run", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 1 });
    const known = world.github.ping(TAG, [UNPINGED], { minutesAgo: 50 });
    const unknown = world.github.ping(TAG, [], { minutesAgo: 30 });
    for (let i = 0; i < 3; i++) await tick(world);
    expect(statusReads(world)).toEqual([statusesOf(unknown), statusesOf(known), statusesOf(unknown), statusesOf(unknown)]);
    expect(pageReads(world)).toBe(3);
    expect((await record())?.pings).toEqual({ [String(known.id)]: { at: madeAt(known), state: "unpinged" } });
  });

  test("a record that says unpinged posts nothing and says nothing; a retry's record that says pinged posts", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 0.5 });
    world.github.ping(TAG, [UNPINGED]);
    await tick(world);
    await tick(world, 30);
    expect(world.reddit.own()).toEqual([]);
    expect(world.reddit.notes).toEqual([]);

    world.github.ping(TAG, [PINGED]);
    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
  });

  test("a record with no status in a known form doesn't post: modmail hears once, 30 minutes after the record was made", async () => {
    const world = onSchedule();
    world.github.add(TAG);
    const ping = world.github.ping(TAG, [], { minutesAgo: 0 });
    await tick(world);
    world.github.status(ping, "v1 cleared");
    await tick(world, 14);
    expect(world.reddit.notes).toEqual([]);

    await tick(world, 1);
    expect(subjects(world)).toEqual([UNCONFIRMED]);
    expect(world.reddit.notes[0].body).toContain(`If the release should be on Reddit, run **Sync a release post** from the subreddit's moderator menu with the tag \`${TAG}\`.`);
    await tick(world);
    expect(world.reddit.notes).toHaveLength(1);
    expect(world.reddit.own()).toEqual([]);
  });

  test("the 30 minutes are counted only on a read that worked", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 1 });
    world.github.ping(TAG, [], { minutesAgo: 45 });
    world.github.respond = (url) => (url.pathname.endsWith("/statuses") ? json({ message: "Bad Gateway" }, 502) : null);
    await tick(world);
    await tick(world);
    expect(world.reddit.notes).toEqual([]);

    world.github.respond = null;
    await tick(world);
    expect(subjects(world)).toEqual([UNCONFIRMED]);
  });

  test("the note waits until every one of the release's records has a known status or was read on the run", async () => {
    // The older record's read fails, so it may say pinged.
    let world = onSchedule();
    world.github.add(TAG, { hoursAgo: 1 });
    const older = world.github.ping(TAG, [UNPINGED], { minutesAgo: 50 });
    world.github.ping(TAG, [], { minutesAgo: 40 });
    world.github.respond = (url) => (url.pathname.includes(`/deployments/${String(older.id)}/`) ? json({ message: "Bad Gateway" }, 502) : null);
    await tick(world);
    expect(world.reddit.notes).toEqual([]);
    world.github.respond = null;
    await tick(world);
    expect(subjects(world)).toEqual([UNCONFIRMED]);

    // The older record's status is kept from the run before, when the newer was under 30 minutes old.
    await clean();
    world = onSchedule();
    world.github.add(TAG, { hoursAgo: 1 });
    world.github.ping(TAG, [UNPINGED], { minutesAgo: 50 });
    world.github.ping(TAG, [], { minutesAgo: 0 });
    await tick(world);
    expect(world.reddit.notes).toEqual([]);
    await tick(world);
    expect(subjects(world)).toEqual([UNCONFIRMED]);
  });

  test("a run makes 4 reads at most, of records and statuses together: the newest release first, and its newest record first", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 1 });
    const pinged = world.github.ping(TAG, [PINGED], { minutesAgo: 50 });
    const unpinged = world.github.ping(TAG, [UNPINGED], { minutesAgo: 40 });
    world.github.add(TAG_2, { hoursAgo: 0.5 });
    const retries = [25, 20, 15].map((minutesAgo) => world.github.ping(TAG_2, [UNPINGED], { minutesAgo }));
    await tick(world);
    expect(urls(world).slice(1)).toEqual([recordsOf(TAG_2), ...[retries[2], retries[1], retries[0]].map((ping) => statusesOf(ping))]);
    expect(world.reddit.own()).toEqual([]);

    // The next run starts after the release where this one stopped.
    const before = urls(world).length;
    await tick(world);
    expect(urls(world).slice(before + 1)).toEqual([recordsOf(TAG), statusesOf(unpinged), statusesOf(pinged), recordsOf(TAG_2)]);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.12.5 is out"]);
  });

  test("a run that runs out of reads keeps the release it stopped at, and the next with reads due starts after it, so newer releases can't keep a ping unread", async () => {
    const world = onSchedule();
    // Five releases over 2 hours old, so they're read at :07; the oldest has a ping.
    const tags = [1, 2, 3, 4, 5].map((patch) => `autogpt-platform-beta-v0.13.${patch}`);
    tags.forEach((tag, index) => world.github.add(tag, { hoursAgo: 10 - index }));
    const ping = world.github.ping(tags[0], [PINGED], { minutesAgo: 9 * 60 });
    await tick(world);
    expect(pingReads(world)).toEqual([tags[4], tags[3], tags[2], tags[1]].map((tag) => recordsOf(tag)));
    expect(world.reddit.own()).toEqual([]);

    // The runs at :22, :37 and :52 have no reads due, and keep where it stopped.
    const before = urls(world).length;
    for (let i = 0; i < 4; i++) await tick(world);
    expect(pingReads(world, before)).toEqual([recordsOf(tags[0]), statusesOf(ping), recordsOf(tags[4]), recordsOf(tags[3])]);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.13.1 is out"]);
  });

  test("a run that runs out in the middle of a release's records keeps that release too, so the next starts with the one after it", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 1 });
    const pinged = world.github.ping(TAG, [PINGED], { minutesAgo: 50 });
    world.github.add(TAG_2, { hoursAgo: 0.5 });
    // Four records with no known status yet, which are read again while under 2 hours old.
    const stuck = [25, 20, 15, 10].map((minutesAgo) => world.github.ping(TAG_2, [], { minutesAgo }));
    await tick(world);
    expect(pingReads(world)).toEqual([recordsOf(TAG_2), ...[stuck[3], stuck[2], stuck[1]].map((ping) => statusesOf(ping))]);

    const before = urls(world).length;
    await tick(world);
    expect(pingReads(world, before)).toEqual([recordsOf(TAG), statusesOf(pinged), recordsOf(TAG_2), statusesOf(stuck[3])]);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.12.5 is out"]);
  });

  test("a run that runs out before reading any status of a release keeps the tag before it, so the next run starts with that release", async () => {
    const world = onSchedule();
    // Three newer releases wait, all over 2 hours old; the oldest has a ping.
    const tags = [1, 2, 3, 4].map((patch) => `autogpt-platform-beta-v0.13.${patch}`);
    tags.forEach((tag, index) => world.github.add(tag, { hoursAgo: 10 - index }));
    const ping = world.github.ping(tags[0], [PINGED], { minutesAgo: 9 * 60 });
    // 12:07: the three newer releases' records, then the oldest's, and no read left for its record's statuses.
    await tick(world);
    expect(pingReads(world)).toEqual([tags[3], tags[2], tags[1], tags[0]].map((tag) => recordsOf(tag)));
    expect(await redis.get("releases:ping-reads-stopped-at")).toBe(tags[1]);

    // 13:07 starts with the oldest.
    const before = urls(world).length;
    for (let i = 0; i < 4; i++) await tick(world);
    expect(pingReads(world, before)).toEqual([recordsOf(tags[0]), statusesOf(ping), recordsOf(tags[3]), recordsOf(tags[2])]);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.13.1 is out"]);
  });

  test("with 3, 7 or 11 newer releases waiting, an older release's ping is read and posted within a few runs at :07", async () => {
    const cases: [number, string][] = [
      [3, "13:07"],
      [7, "14:07"],
      [11, "15:07"],
    ];
    for (const [newer, at] of cases) {
      const label = `${newer} newer`;
      await clean();
      const world = onSchedule();
      const tags = Array.from({ length: newer + 1 }, (_, index) => `autogpt-platform-beta-v0.13.${index + 1}`);
      tags.forEach((tag, index) => world.github.add(tag, { hoursAgo: 20 - index }));
      world.github.ping(tags[0], [PINGED], { minutesAgo: 19 * 60 });
      expect(await firstPostAt(world, 4 * 6), label).toBe(at);
      expect(world.reddit.own().map((post) => post.title), label).toEqual(["AutoGPT Platform v0.13.1 is out"]);
    }
  });

  test("a run that reads only releases under 2 hours old leaves the kept tag as it was, so the next run at :07 goes on from it", async () => {
    const world = onSchedule();
    // Three newer releases wait, the newest under 2 hours old; the oldest has a ping.
    const tags = [1, 2, 3, 4].map((patch) => `autogpt-platform-beta-v0.13.${patch}`);
    tags.forEach((tag, index) => world.github.add(tag, { hoursAgo: index === 3 ? 0.5 : 10 - index }));
    world.github.ping(tags[0], [PINGED], { minutesAgo: 9 * 60 });
    // 12:07 keeps v0.13.2.
    await tick(world);

    // 12:22, 12:37 and 12:52 read only the newest, and pass over the rest.
    for (let i = 0; i < 3; i++) {
      const before = urls(world).length;
      await tick(world);
      expect(pingReads(world, before)).toEqual([recordsOf(tags[3])]);
      expect(await redis.get("releases:ping-reads-stopped-at")).toBe(tags[1]);
    }
    await tick(world);
    expect(world.reddit.own().map((post) => post.title)).toEqual(["AutoGPT Platform v0.13.1 is out"]);
  });

  test("a run that finishes its reads starts the next at the newest again, and one that fails leaves where the last stopped", async () => {
    const world = onSchedule();
    const tags = [1, 2, 3, 4, 5].map((patch) => `autogpt-platform-beta-v0.13.${patch}`);
    tags.forEach((tag, index) => world.github.add(tag, { hoursAgo: 10 - index }));
    // 12:07 stops at v0.13.2.
    await tick(world);

    // 13:07: v0.13.1's read fails, so 14:07 starts after v0.13.2 again.
    world.github.respond = (url) => (url.search.includes(`ref=${tags[0]}&`) ? json({ message: "Bad Gateway" }, 502) : null);
    let before = urls(world).length;
    await tick(world, 60);
    expect(pingReads(world, before)).toEqual([recordsOf(tags[0])]);
    world.github.respond = null;

    // Two get a post, so 14:07 needs fewer reads than the cap, and finishes them.
    await menu(world, ENDPOINTS.syncForm, { tag: tags[4] });
    await menu(world, ENDPOINTS.syncForm, { tag: tags[3] });
    before = urls(world).length;
    await tick(world, 60);
    expect(pingReads(world, before)).toEqual([tags[0], tags[2], tags[1]].map((tag) => recordsOf(tag)));

    before = urls(world).length;
    await tick(world, 60);
    expect(pingReads(world, before)).toEqual([tags[2], tags[1], tags[0]].map((tag) => recordsOf(tag)));
  });

  test("with more than 5 records for one release the app can't tell: it reads no statuses, posts nothing, and modmail hears once", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 1 });
    for (let i = 0; i < 6; i++) world.github.ping(TAG, [PINGED], { minutesAgo: 50 - i });
    await tick(world);
    await tick(world);
    expect(statusReads(world)).toEqual([]);
    expect(world.reddit.own()).toEqual([]);
    expect(subjects(world)).toEqual([UNCONFIRMED]);

    // 50 records cost the same: one read a run, and the one note.
    for (let i = 0; i < 44; i++) world.github.ping(TAG, [UNPINGED], { minutesAgo: 40 });
    const before = urls(world).length;
    await tick(world);
    expect(urls(world).slice(before)).toEqual([RELEASES, recordsOf()]);
    expect(world.reddit.notes).toHaveLength(1);
  });

  test("a full page of records on the release's tag means the app can't tell, whatever's on it, and records on other tags don't fill it", async () => {
    // Records on its tag for another GitHub release, such as one deleted since.
    const others = (world: World, count: number) => {
      for (let i = 0; i < count; i++) world.github.ping(TAG, [PINGED], { releaseId: 999, minutesAgo: 30 });
    };
    const cases: [string, (world: World) => void, boolean][] = [
      ["100 for another release", (world) => others(world, 100), false],
      ["99 for another release, and its own", (world) => (others(world, 99), world.github.ping(TAG)), false],
      ["98 for another release, and its own", (world) => (others(world, 98), world.github.ping(TAG)), true],
      [
        "100 on other tags, and its own",
        (world) => {
          for (let i = 0; i < 100; i++) world.github.ping(`autogpt-platform-beta-v0.11.${i}`, [PINGED], { releaseId: 100 + i, minutesAgo: 30 });
          world.github.ping(TAG);
        },
        true,
      ],
    ];
    for (const [label, setUp, posts] of cases) {
      await clean();
      const world = onSchedule();
      world.github.add(TAG);
      setUp(world);
      await tick(world);
      await tick(world);
      if (posts) {
        expect(world.reddit.own(), label).toHaveLength(1);
        continue;
      }
      expect(world.reddit.own(), label).toEqual([]);
      expect(statusReads(world), label).toEqual([]);
      expect(subjects(world), label).toEqual([UNCONFIRMED]);
    }
  });

  test("one page of a record's statuses is read: a full page with no known form is no known form", async () => {
    const world = onSchedule();
    world.github.add(TAG);
    const ping = world.github.ping(TAG, [PINGED, ...Array.from({ length: 100 }, () => "v1 cleared")]);
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect(statusReads(world)).toEqual([statusesOf(ping)]);
  });

  test("a failed read of the records or of a record's statuses is never no ping: nothing is posted, noted or kept, it's counted, GitHub's wait is kept, and the next good read posts", async () => {
    const failures: [string, (world: World) => Response | "timeout"][] = [
      ["a 404", () => json({ message: "Not Found" }, 404)],
      [
        "a 403 with a reset time",
        (world) => json({ message: "API rate limit exceeded" }, 403, { "x-ratelimit-remaining": "0", "x-ratelimit-reset": String((world.clock.now + 40 * MINUTE) / 1000) }),
      ],
      ["a 200 with an object", () => json({ message: "Not a list" })],
      ["a 200 that isn't JSON", () => new Response("<html></html>", { status: 200 })],
      ["no answer", () => "timeout"],
    ];
    for (const read of ["/deployments", "/statuses"]) {
      for (const [failure, answer] of failures) {
        const label = `${read}: ${failure}`;
        await clean();
        const world = onSchedule();
        world.github.add(TAG, { hoursAgo: 0.5 });
        // Over 30 minutes old at the run, so a note would be due.
        world.github.ping(TAG, [PINGED], { minutesAgo: 30 });
        world.github.respond = (url) => (url.pathname.endsWith(read) ? answer(world) : null);
        await tick(world);
        expect(world.reddit.own(), label).toEqual([]);
        expect(world.reddit.notes, label).toEqual([]);
        expect((await record())?.pings, label).toBeUndefined();
        expect(await redis.get("releases:github:refused"), label).toBe("1");
        expect(await redis.get("releases:github:failing-since"), label).toBeFalsy();
        const wait = await redis.get("releases:github:wait-until");
        if (failure === "a 403 with a reset time") expect(Number(wait), label).toBe(world.clock.now + 40 * MINUTE);
        else expect(wait, label).toBeFalsy();

        world.github.respond = null;
        world.clock.now += 45 * MINUTE;
        await tick(world);
        expect(world.reddit.own(), label).toHaveLength(1);
      }
    }
  });

  test("a failed status read keeps what the run read before it", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 1 });
    const older = world.github.ping(TAG, [PINGED], { minutesAgo: 50 });
    const newer = world.github.ping(TAG, [UNPINGED], { minutesAgo: 30 });
    world.github.respond = (url) => (url.pathname.includes(`/deployments/${String(older.id)}/`) ? json({ message: "Bad Gateway" }, 502) : null);
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect((await record())?.pings).toEqual({ [String(newer.id)]: { at: madeAt(newer), state: "unpinged" } });

    world.github.respond = null;
    await tick(world);
    expect(statusReads(world)).toEqual([statusesOf(newer), statusesOf(older), statusesOf(older)]);
    expect(world.reddit.own()).toHaveLength(1);
  });

  test("come after the run's edits and take-downs, and a refusal leaves those done", async () => {
    const world = onSchedule();
    world.github.add(TAG, { hoursAgo: 30 });
    world.github.add(TAG_2, { hoursAgo: 29 });
    await menu(world, ENDPOINTS.syncForm, { tag: TAG });
    await menu(world, ENDPOINTS.syncForm, { tag: TAG_2 });
    const [first, second] = world.reddit.own();
    world.github.remove(TAG_2);
    await tick(world);

    world.github.release(TAG).body = highlightsNotes("**Changed.** Text.");
    world.github.add(TAG_3);
    world.github.ping(TAG_3);
    world.github.respond = (url) => (url.pathname.endsWith("/deployments") ? json({ message: "Bad Gateway" }, 502) : null);
    let before: string[] = [];
    world.github.during = async () => {
      if (world.github.requests.at(-1)?.url === recordsOf(TAG_3)) before = [...world.reddit.calls];
    };
    const calls = world.reddit.calls.length;
    await tick(world);
    expect(first.body).toContain("**Changed.**");
    expect(second.removed).toBe(true);
    expect(world.reddit.own()).toHaveLength(2);
    expect(before.slice(calls)).toEqual(expect.arrayContaining(["edit", "remove"]));
  });

  test("a pause while they're under way posts nothing that run, and the release posts on the next", async () => {
    const world = onSchedule();
    world.github.add(TAG);
    const ping = world.github.ping(TAG);
    // The schedule finds the app paused while this run reads the record's statuses.
    world.github.during = async () => {
      if (world.github.requests.at(-1)?.url === statusesOf(ping)) await forgetReads();
    };
    await tick(world);
    world.github.during = null;
    expect(statusReads(world)).toEqual([statusesOf(ping)]);
    expect(world.reddit.own()).toEqual([]);

    await tick(world);
    expect(world.reddit.own()).toHaveLength(1);
  });
});

describe("after the first post", () => {
  test("a post follows its release, not the record: the record changing or going leaves the post, edits go on, and no record is read", async () => {
    const world = onSchedule();
    world.github.add(TAG);
    const ping = world.github.ping(TAG);
    await tick(world);
    const [post] = world.reddit.own();

    world.github.status(ping, UNPINGED);
    await tick(world);
    world.github.deployments = [];
    world.github.release(TAG).body = highlightsNotes("**Changed.** Text.");
    await tick(world);
    expect(post).toMatchObject({ removed: false, edits: 1 });
    expect(post.body).toContain("**Changed.**");
    expect(pageReads(world)).toBe(1);
  });

  test("a release that gets its highlights after 24 hours isn't noted", async () => {
    const world = onSchedule();
    const release = world.github.add(TAG, { notes: NO_HIGHLIGHTS, hoursAgo: 2 });
    await tick(world);
    world.clock.now += DAY;
    release.body = NOTES;
    await tick(world);
    await tick(world);
    expect(world.reddit.own()).toEqual([]);
    expect(world.reddit.notes).toEqual([]);
  });
});

describe("test mode", () => {
  inTestSubreddit("reads the test repository's records in the same environment, never the Discord job's test records", async () => {
    const world = onSchedule("someone/scratch");
    const tag = "autogpt-platform-v9.9.1";
    world.github.add(tag);
    world.github.ping(tag, [PINGED], { environment: "discord-announcements-test-record" });
    await tick(world);
    expect(world.reddit.own()).toEqual([]);

    const ping = world.github.ping(tag);
    await tick(world);
    expect(world.reddit.own().map((post) => post.subredditName)).toEqual(["TestSub"]);
    const scratch = "https://api.github.com/repos/someone/scratch";
    const records = recordsOf(tag, scratch);
    expect(urls(world).filter((url) => url.includes("/deployments"))).toEqual([records, records, statusesOf(ping, scratch)]);
  });
});
