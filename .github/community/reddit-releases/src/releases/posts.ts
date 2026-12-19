import { DAY, HOUR, errorText, log, type Deps, type Where } from "../env";
import { GitHubError } from "../github";
import { releaseLock, takeLock } from "../lock";
import type { PostState } from "../reddit";
import type { Config } from "./config";
import { PAGE_SIZE, listReleases, releaseByTag, type Release } from "./github";
import * as notes from "./notes";
import { isPlatformTag, render, versionOf, type Rendered } from "./render";
import {
  LOCK,
  botFlairSet,
  countRead,
  lastGoodRead,
  markBotFlairSet,
  markGoodRead,
  markOutageNoted,
  outageNoted,
  readRecords,
  saveRecord,
  startOutageClock,
  type ReleaseRecord,
} from "./store";

// An automatic run posts only a release published this recently.
export const FRESH_WINDOW = 24 * HOUR;
// A post is read on each run for this long after it goes up, so a removal by
// a filter, a moderator or Reddit is noticed.
export const WATCH_WINDOW = 14 * DAY;
// A posted release missing from GitHub's newest page this many runs in a row
// is looked up by its tag before its post comes down.
const MISSING_RUNS = 2;
// Modmail hears about GitHub after this long without a read that worked.
export const OUTAGE_NOTICE = 6 * HOUR;
// The user flair the app's account wears.
export const BOT_FLAIR = "Bot";

export const BUSY = "Another check is running. Try again in a minute.";

interface Run {
  deps: Deps;
  where: Where;
  config: Config;
  records: Map<string, ReleaseRecord>;
  // Each record as Redis holds it, so unchanged records aren't written again.
  stored: Map<string, string>;
  done: string[];
  username?: string;
}

function name(tag: string): string {
  return `AutoGPT Platform ${versionOf(tag)}`;
}

function isLive(release: Release): boolean {
  return isPlatformTag(release.tag) && !release.draft && !release.prerelease;
}

function blank(release: Release): ReleaseRecord {
  return {
    releaseId: release.id,
    createdAt: release.createdAt,
    status: "seen",
    digest: "",
    missing: 0,
    highlighted: false,
    approved: false,
  };
}

async function save(run: Run, tag: string, record: ReleaseRecord): Promise<void> {
  run.records.set(tag, record);
  const json = JSON.stringify(record);
  if (run.stored.get(tag) === json) return;
  await saveRecord(tag, record);
  run.stored.set(tag, json);
}

function renderFor(run: Run, release: Release): Rendered {
  return render(release.tag, release.notes, { repository: run.config.repository, footer: run.config.footer });
}

async function appUsername(run: Run): Promise<string> {
  run.username ??= await run.deps.reddit.appUsername();
  return run.username;
}

async function withLock<T>(deps: Deps, where: Where, config: Config, busy: T, work: (run: Run) => Promise<T>): Promise<T> {
  const token = await takeLock(LOCK);
  if (!token) {
    log("busy");
    return busy;
  }
  try {
    const records = await readRecords();
    const stored = new Map([...records].map(([tag, record]) => [tag, JSON.stringify(record)]));
    return await work({ deps, where, config, records, stored, done: [] });
  } finally {
    await releaseLock(LOCK, token);
  }
}

// One release's failure doesn't stop the others; the next run tries again.
async function guard(run: Run, tag: string, work: () => Promise<void>): Promise<void> {
  try {
    await work();
  } catch (error) {
    log("release_failed", { tag, error: errorText(error) });
    run.done.push(`${name(tag)}: a step failed, and the app tries again on its next run.`);
  }
}

async function note(run: Run, tag: string, record: ReleaseRecord, cause: string, message: notes.Note): Promise<void> {
  // Once per release and cause.
  if (record.note !== cause) {
    try {
      await run.deps.reddit.sendModNote(run.where.subredditId, message.subject, message.body);
      record.note = cause;
      log("noted", { tag, cause });
    } catch (error) {
      log("note_failed", { tag, cause, error: errorText(error) });
    }
  }
  await save(run, tag, record);
}

// --- The schedule -------------------------------------------------------------

// The job the schedule runs every 15 minutes, and Check releases now.
export async function checkReleases(deps: Deps, where: Where, config: Config): Promise<string[]> {
  if (!config.autoPost) {
    log("check_skipped", { reason: "posting is off" });
    return ["Posting releases automatically is off in the app's settings."];
  }
  return withLock(deps, where, config, [BUSY], async (run) => {
    let releases: Release[];
    try {
      releases = await listReleases(deps, config.repository);
    } catch (error) {
      if (!(error instanceof GitHubError)) throw error;
      await githubFailed(run, error);
      return ["GitHub didn't answer, so nothing changed. The app tries again in 15 minutes."];
    }
    await githubWorked(run);
    const live = releases.filter(isLive);
    // Oldest first, so posts go up in the order the releases came out.
    for (const release of [...live].reverse()) await guard(run, release.tag, () => follow(run, release));
    const liveTags = new Set(live.map((release) => release.tag));
    for (const [tag, record] of [...run.records]) {
      if (!liveTags.has(tag)) await guard(run, tag, () => missing(run, tag, record, releases));
    }
    log("check_done", { releases: releases.length, test: config.testMode, actions: run.done.length });
    return run.done.length ? run.done : ["Nothing to do: the release posts match their notes."];
  });
}

async function githubWorked(run: Run): Promise<void> {
  const counts = await countRead(false);
  await markGoodRead(run.deps.now());
  log("github_read", counts);
}

async function githubFailed(run: Run, error: GitHubError): Promise<void> {
  const counts = await countRead(true);
  log("github_refused", { status: error.status, ...counts });
  const now = run.deps.now();
  const last = await lastGoodRead();
  if (last === null) {
    await startOutageClock(now);
    return;
  }
  if (now - last < OUTAGE_NOTICE || (await outageNoted())) return;
  const message = notes.outage();
  try {
    await run.deps.reddit.sendModNote(run.where.subredditId, message.subject, message.body);
    await markOutageNoted();
    log("noted", { cause: "outage" });
  } catch (sendError) {
    log("note_failed", { cause: "outage", error: errorText(sendError) });
  }
}

// A release on GitHub's newest page, as the schedule sees it.
async function follow(run: Run, release: Release): Promise<void> {
  const tag = release.tag;
  const record = run.records.get(tag);
  const rendered = renderFor(run, release);
  const fresh = run.deps.now() - Date.parse(release.publishedAt ?? "") < FRESH_WINDOW;

  if (!record || record.status === "seen") {
    if (rendered.highlights && fresh) {
      await firstPost(run, release, rendered, record);
      return;
    }
    // A release the app doesn't post still gets a record, so a later change
    // to its notes can be told apart from a first sighting.
    const changed = record !== undefined && record.digest !== rendered.digest;
    if (record && !changed) return;
    const seen: ReleaseRecord = { ...(record ?? blank(release)), releaseId: release.id, createdAt: release.createdAt, digest: rendered.digest };
    if (changed && rendered.highlights && !fresh) {
      run.done.push(`${name(tag)} has highlights now, but it came out over 24 hours ago, so it takes a sync.`);
      await note(run, tag, seen, "late", notes.late(tag, run.config.repository));
    } else {
      await save(run, tag, seen);
    }
    return;
  }

  record.releaseId = release.id;
  record.createdAt = release.createdAt;
  switch (record.status) {
    case "pending":
      // A run stopped between saying it would post and hearing back.
      record.status = "unknown";
      run.done.push(`The app can't tell whether it posted ${name(tag)}. Check the subreddit, then sync.`);
      await note(run, tag, record, "unknown", notes.unknown(tag, run.config.repository));
      return;
    case "unknown":
    case "removed":
      await save(run, tag, record);
      return;
    case "gone":
      await bringBack(run, tag, record, rendered);
      return;
    case "posted":
      record.missing = 0;
      if (record.digest !== rendered.digest) await edit(run, tag, record, rendered);
      else if (run.deps.now() - (record.postedAt ?? 0) < WATCH_WINDOW) await watch(run, tag, record);
      await save(run, tag, record);
  }
}

// A posted release that isn't live on GitHub's newest page.
async function missing(run: Run, tag: string, record: ReleaseRecord, releases: Release[]): Promise<void> {
  if (record.status !== "posted") return;
  if (agedOut(record, releases)) {
    record.missing = 0;
    await save(run, tag, record);
    return;
  }
  record.missing += 1;
  if (record.missing < MISSING_RUNS) {
    await save(run, tag, record);
    return;
  }
  const release = await releaseByTag(run.deps, run.config.repository, tag);
  if (release && isLive(release)) {
    record.missing = 0;
    await save(run, tag, record);
    return;
  }
  await takeDown(run, tag, record, "gone");
  log("gone", { tag, post: record.postId });
  run.done.push(`${name(tag)} is no longer published on GitHub, so its post was removed. It comes back if the release is published again.`);
}

// Older than every release on a full newest page: the app no longer follows
// it, and its absence says nothing.
function agedOut(record: ReleaseRecord, releases: Release[]): boolean {
  if (releases.length < PAGE_SIZE) return false;
  const oldest = Math.min(...releases.map((release) => Date.parse(release.createdAt)));
  return Date.parse(record.createdAt) < oldest;
}

// --- Posts --------------------------------------------------------------------

async function firstPost(run: Run, release: Release, rendered: Rendered, previous?: ReleaseRecord): Promise<void> {
  const tag = release.tag;
  const { reddit } = run.deps;
  const record: ReleaseRecord = {
    ...(previous ?? blank(release)),
    releaseId: release.id,
    createdAt: release.createdAt,
    missing: 0,
    note: undefined,
  };

  // A post with this title may already be up: one made before a reinstall
  // wiped the records, or one whose answer was lost.
  const existing = await reddit.findOwnPost(run.where.subredditName, await appUsername(run), rendered.title);
  if (existing) {
    Object.assign(record, { status: "posted", postId: existing, postedAt: run.deps.now(), digest: "" });
    await save(run, tag, record);
    log("adopted", { tag, post: existing });
    run.done.push(`Found the post for ${name(tag)} already up, and took it over.`);
    await edit(run, tag, record, rendered);
    return;
  }

  const flair = await postFlair(run);
  Object.assign(record, { status: "pending", digest: rendered.digest });
  await save(run, tag, record);
  let postId: string;
  try {
    postId = await reddit.submit(run.where.subredditName, rendered.title, rendered.body, flair.id);
  } catch (error) {
    log("post_failed", { tag, error: errorText(error) });
    record.status = "unknown";
    run.done.push(`Posting ${name(tag)} failed, or its answer was lost. Check the subreddit, then sync.`);
    await note(run, tag, record, "unknown", notes.unknown(tag, run.config.repository));
    return;
  }
  Object.assign(record, { status: "posted", postId, postedAt: run.deps.now() });
  await save(run, tag, record);
  log("posted", { tag, post: postId, test: run.config.testMode });
  run.done.push(`Posted ${name(tag)}.`);

  // The app's account is new, and Reddit's filters may hold its post.
  try {
    if (!(await watch(run, tag, record))) return;
  } catch (error) {
    log("read_failed", { tag, post: postId, error: errorText(error) });
  }
  const problems = [...(flair.problem ? [flair.problem] : []), ...(await wearBotFlair(run)), ...(await highlight(run, tag, record))];
  if (problems.length) {
    await note(run, tag, record, "by-hand", notes.byHand(tag, permalinkOf(run.where.subredditName, postId), problems));
  }
}

function permalinkOf(subredditName: string, postId: string): string {
  return `https://www.reddit.com/r/${subredditName}/comments/${postId.replace(/^t3_/, "")}/`;
}

// Reads the post. One held by a filter is approved, once; any other removal
// is left alone and reported. Returns the post while it is up.
async function watch(run: Run, tag: string, record: ReleaseRecord): Promise<PostState | null> {
  const postId = record.postId as string;
  const post = await run.deps.reddit.readPost(postId);
  if (!post.removed) return post;
  if (!record.approved && heldByFilter(post)) {
    await run.deps.reddit.approve(postId);
    record.approved = true;
    await save(run, tag, record);
    log("approved", { tag, post: postId, removedBy: post.removedBy ?? null });
    run.done.push(`A filter held the post for ${name(tag)}, so the app approved it.`);
    return post;
  }
  record.status = "removed";
  log("removed_by_others", { tag, post: postId, removedBy: post.removedBy ?? null });
  run.done.push(`The post for ${name(tag)} was removed, so the app leaves it.`);
  await note(run, tag, record, "removed", notes.removed(tag, post.permalink));
  return null;
}

function heldByFilter(post: PostState): boolean {
  return post.removedBy === undefined || post.removedBy === "automod_filtered" || post.removedBy === "reddit";
}

async function edit(run: Run, tag: string, record: ReleaseRecord, rendered: Rendered): Promise<void> {
  if (!(await watch(run, tag, record))) return;
  await run.deps.reddit.edit(record.postId as string, rendered.body);
  record.digest = rendered.digest;
  await save(run, tag, record);
  log("edited", { tag, post: record.postId, highlights: Boolean(rendered.highlights) });
  run.done.push(
    rendered.highlights
      ? `Edited the post for ${name(tag)} to match the notes.`
      : `Cut the post for ${name(tag)} down to its links: the notes have no Highlights section.`,
  );
}

// The release was published again after its post came down for it.
async function bringBack(run: Run, tag: string, record: ReleaseRecord, rendered: Rendered): Promise<void> {
  const postId = record.postId as string;
  await run.deps.reddit.approve(postId);
  Object.assign(record, { status: "posted", missing: 0, note: undefined });
  await save(run, tag, record);
  if (record.digest !== rendered.digest) {
    await run.deps.reddit.edit(postId, rendered.body);
    record.digest = rendered.digest;
    await save(run, tag, record);
  }
  log("restored", { tag, post: postId });
  run.done.push(`${name(tag)} is published again, so its post is back.`);
}

// Removes the post as a moderator, which can be undone, and drops its
// highlight.
async function takeDown(run: Run, tag: string, record: ReleaseRecord, status: "gone" | "removed"): Promise<void> {
  const postId = record.postId as string;
  await run.deps.reddit.remove(postId);
  if (record.highlighted) {
    try {
      await run.deps.reddit.unhighlight(postId);
    } catch (error) {
      log("unhighlight_failed", { tag, post: postId, error: errorText(error) });
    }
    record.highlighted = false;
  }
  Object.assign(record, { status, missing: 0 });
  await save(run, tag, record);
}

async function postFlair(run: Run): Promise<{ id?: string; problem?: string }> {
  const text = run.config.postFlair;
  if (!text) return {};
  try {
    const id = await run.deps.reddit.postFlairId(run.where.subredditName, text);
    if (id) return { id };
    return { problem: `There is no post flair called "${text}", so the post has none. Set it by hand, and create the flair for the next release.` };
  } catch (error) {
    log("flair_failed", { error: errorText(error) });
    return { problem: `The app couldn't read the post flairs, so the post has no "${text}" flair. Set it by hand.` };
  }
}

// The Bot user flair, where the subreddit has one. A subreddit without one
// isn't told about it: not every subreddit flairs its bots.
async function wearBotFlair(run: Run): Promise<string[]> {
  if (await botFlairSet()) return [];
  const { reddit } = run.deps;
  try {
    const id = await reddit.userFlairId(run.where.subredditName, BOT_FLAIR);
    if (!id) {
      log("bot_flair_missing");
      return [];
    }
    await reddit.setUserFlair(run.where.subredditName, await appUsername(run), id);
    await markBotFlairSet();
    return [];
  } catch (error) {
    log("user_flair_failed", { error: errorText(error) });
    return [`Giving the app's account the "${BOT_FLAIR}" user flair failed. Give it by hand.`];
  }
}

// Highlights a new post for the set number of days, in place of the last
// release's. The app only moves its own highlights, and never puts one back.
async function highlight(run: Run, tag: string, record: ReleaseRecord): Promise<string[]> {
  const days = run.config.highlightDays;
  if (days <= 0) return [];
  const { reddit } = run.deps;
  try {
    const earlier = [...run.records].filter(([other, r]) => other !== tag && r.highlighted && r.postId);
    if (earlier.length) {
      const current = new Set(await reddit.highlightedPostIds());
      for (const [other, r] of earlier) {
        if (current.has(r.postId as string)) await reddit.unhighlight(r.postId as string);
        r.highlighted = false;
        await save(run, other, r);
      }
    }
    await reddit.highlight(record.postId as string, new Date(run.deps.now() + days * DAY));
    record.highlighted = true;
    await save(run, tag, record);
    return [];
  } catch (error) {
    log("highlight_failed", { tag, error: errorText(error) });
    return ["Highlighting the post failed. Add it to the community highlights by hand, if you want it there."];
  }
}

// --- Moderators' menu items ----------------------------------------------------

const NOT_A_TAG = "That isn't a platform release tag, such as autogpt-platform-beta-v0.12.5.";

// Posts a release, or brings its post in line with the notes. No 24-hour
// limit.
export async function syncRelease(deps: Deps, where: Where, config: Config, tag: string): Promise<string> {
  if (!isPlatformTag(tag)) return NOT_A_TAG;
  return withLock(deps, where, config, BUSY, async (run) => {
    let release: Release | null;
    try {
      release = await releaseByTag(deps, config.repository, tag);
    } catch (error) {
      if (!(error instanceof GitHubError)) throw error;
      log("github_refused", { status: error.status, tag });
      return "GitHub didn't answer. Try again in a few minutes.";
    }
    const record = run.records.get(tag);
    if (!release || !isLive(release)) {
      if (record?.status === "posted") {
        await takeDown(run, tag, record, "gone");
        log("gone", { tag, post: record.postId });
        return `${name(tag)} isn't published on GitHub, so its post was removed.`;
      }
      return `${name(tag)} isn't published on GitHub, so there's nothing to post.`;
    }
    const rendered = renderFor(run, release);
    if (!record?.postId) {
      if (!rendered.highlights) return `The notes for ${name(tag)} have no usable Highlights section, so nothing was posted.`;
      await firstPost(run, release, rendered, record);
      return run.done.join(" ");
    }
    return restore(run, release, record, rendered);
  });
}

// A sync of a release that has a post: the same post, up and in line with the
// notes.
async function restore(run: Run, release: Release, record: ReleaseRecord, rendered: Rendered): Promise<string> {
  const tag = release.tag;
  const postId = record.postId as string;
  const { reddit } = run.deps;
  const post = await reddit.readPost(postId);
  if (post.removed) await reddit.approve(postId);
  const changed = record.digest !== rendered.digest;
  if (changed) await reddit.edit(postId, rendered.body);
  Object.assign(record, {
    status: "posted",
    digest: rendered.digest,
    missing: 0,
    note: undefined,
    releaseId: release.id,
    createdAt: release.createdAt,
  });
  await save(run, tag, record);
  log("synced", { tag, post: postId, restored: post.removed, edited: changed });
  if (post.removed) return `Put the post for ${name(tag)} back${changed ? " and brought it in line with the notes" : ""}.`;
  return changed ? `Edited the post for ${name(tag)} to match the notes.` : `The post for ${name(tag)} already matches the notes.`;
}

export async function removeRelease(deps: Deps, where: Where, config: Config, tag: string): Promise<string> {
  if (!isPlatformTag(tag)) return NOT_A_TAG;
  return withLock(deps, where, config, BUSY, async (run) => {
    const record = run.records.get(tag);
    if (!record?.postId) return `No post is recorded for ${name(tag)}.`;
    if (record.status === "removed") return `The post for ${name(tag)} is already removed.`;
    await takeDown(run, tag, record, "removed");
    log("removed", { tag, post: record.postId });
    return `Removed the post for ${name(tag)}. Sync a release post puts it back.`;
  });
}
