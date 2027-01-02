import { DAY, HOUR, MINUTE, errorText, log } from "../env";
import { GitHubError } from "../github";
import type { PostState } from "../reddit";
import { PAGE_SIZE, listReleases, releaseByTag, type Release } from "./github";
import * as notes from "./notes";
import { listPingRecords, newestKnown, parsePingRecord, readPingStatuses, type PingRecord } from "./pings";
import { compareVersions, isPlatformTag, render, versionOf, type Rendered } from "./render";
import {
  FRESH_WINDOW,
  WATCH_WINDOW,
  appUsername,
  heldByFilter,
  highlightPost,
  name,
  permalinkOf,
  postFlair,
  putBack,
  wearBotFlair,
  type Run,
} from "./run";
import {
  countRead,
  markFailedRead,
  markGoodRead,
  markPostedByItself,
  pingReadsStoppedAt,
  postedByItself,
  readPauses,
  readRecords,
  saveRecord,
  setPingReadsStoppedAt,
  setWaitUntil,
  waitUntil,
  type KeptPing,
  type ReleaseRecord,
} from "./store";

// The home subreddit's install: the one that reads GitHub and writes the
// release posts.

// A release published while GitHub reads were failing still posts this long
// after it came out, on the first read that works.
const CATCH_UP_WINDOW = 7 * DAY;
// A posted release missing from GitHub's newest page this many runs in a row
// is looked up by its tag before its post comes down.
const MISSING_RUNS = 2;
// When GitHub gives no time to try again, the next run tries.
const GITHUB_DOWN = "GitHub didn't answer, so nothing changed. The app tries again by itself.";

interface Home extends Run {
  records: Map<string, ReleaseRecord>;
  // Each record as Redis holds it, so unchanged records aren't written again.
  stored: Map<string, string>;
}

async function home(run: Run): Promise<Home> {
  const records = await readRecords();
  const stored = new Map([...records].map(([tag, record]) => [tag, JSON.stringify(record)]));
  return { ...run, records, stored };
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
    held: false,
  };
}

async function save(run: Home, tag: string, record: ReleaseRecord): Promise<void> {
  // Modmail's note about a hold covers that hold only, so a post that isn't
  // held has none, and the next hold is noted again.
  if (!record.held) delete record.heldNoted;
  run.records.set(tag, record);
  const json = JSON.stringify(record);
  if (run.stored.get(tag) === json) return;
  await saveRecord(tag, record);
  run.stored.set(tag, json);
}

function renderFor(run: Home, release: Release): Rendered {
  return render(release.tag, release.notes, { repository: run.config.repository, footer: run.config.footer });
}

// One release's failure doesn't stop the others; the next run tries again.
async function guard(run: Home, tag: string, work: () => Promise<void>): Promise<void> {
  try {
    await work();
  } catch (error) {
    log("release_failed", { tag, error: errorText(error) });
    run.done.push(`${name(tag)}: a step failed, and the app tries again on its next run.`);
  }
}

// Once per release and cause.
async function note(run: Home, tag: string, record: ReleaseRecord, cause: string, message: notes.Note): Promise<void> {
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

export async function checkHome(base: Run): Promise<string[]> {
  const run = await home(base);
  const { deps, config } = run;
  const wait = await waitUntil();
  if (wait !== null && deps.now() < wait) {
    log("github_waiting", { until: new Date(wait).toISOString() });
    return [`GitHub asked the app to wait until ${new Date(wait).toISOString()}, so nothing changed yet.`];
  }
  // Counted before the read: a pause while it's under way voids what it finds.
  const pauses = await readPauses();
  let releases: Release[];
  try {
    releases = await listReleases(deps, config.repository, config.githubToken);
  } catch (error) {
    if (!(error instanceof GitHubError)) throw error;
    // No moderator can fix GitHub, and the app catches up by itself, so
    // nobody is told. The team sees it in the app's logs.
    const counts = await countRead(true);
    await markFailedRead(deps.now(), pauses);
    if (error.retryAt !== null) await setWaitUntil(error.retryAt);
    log("github_refused", { status: error.status, retryAt: error.retryAt, ...counts });
    return [GITHUB_DOWN];
  }
  const failingSince = await markGoodRead(deps.now(), pauses);
  log("github_read", await countRead(false));
  // A run found the app paused, or posting off, while GitHub answered: this
  // one posts nothing, so no catch-up outlives the pause.
  if ((await readPauses()) !== pauses) {
    log("check_voided", { reason: "paused while reading GitHub" });
    return ["The app was paused while it read GitHub, so nothing changed."];
  }

  const live = releases.filter(isLive);
  // Oldest first, so posts go up in the order the releases came out.
  for (const release of [...live].reverse()) await guard(run, release.tag, () => follow(run, release, failingSince, pauses));
  const liveTags = new Set(live.map((release) => release.tag));
  for (const [tag, record] of [...run.records]) {
    if (!liveTags.has(tag)) await guard(run, tag, () => missing(run, tag, record, releases));
  }
  // Last, after the run's edits and take-downs.
  if (config.followPings) await postPinged(run, live, pauses);
  log("check_done", { releases: releases.length, test: config.testMode, actions: run.done.length });
  return run.done.length ? run.done : ["Nothing to do: the release posts match their notes."];
}

// Whether the schedule posts a release by itself: "fresh", published in the
// last 24 hours; "catch-up", published while GitHub reads were failing and in
// the last 7 days; or null. `failingSince` is when the failures that this read
// ends began. A release marked for catch-up keeps it on later runs, until a
// pause.
function postsByItself(
  run: Home,
  release: Release,
  record: ReleaseRecord | undefined,
  failingSince: number | null,
  pauses: number,
): "fresh" | "catch-up" | null {
  const published = Date.parse(release.publishedAt ?? "");
  const age = run.deps.now() - published;
  if (age < FRESH_WINDOW) return "fresh";
  if (age >= CATCH_UP_WINDOW) return null;
  if (markedForCatchUp(record, release, pauses) || (failingSince !== null && published > failingSince)) return "catch-up";
  return null;
}

// The mark belongs to the GitHub release that earned it, not to its tag, and
// lasts until a pause.
function markedForCatchUp(record: ReleaseRecord | undefined, release: Release, pauses: number): boolean {
  return record?.catchUp === pauses && record.releaseId === release.id;
}

// A release on GitHub's newest page, as the schedule sees it.
async function follow(run: Home, release: Release, failingSince: number | null, pauses: number): Promise<void> {
  const tag = release.tag;
  const record = run.records.get(tag);
  const rendered = renderFor(run, release);

  if (!record || record.status === "seen") {
    // With the default setting, the ping checks at the end of the run decide.
    const byItself = run.config.followPings ? null : postsByItself(run, release, record, failingSince, pauses);
    if (rendered.highlights && byItself) {
      // Marked first: if this run fails before the post, a later one still
      // catches the release up, though the read that found it is over. That
      // includes one from the outage that is still under 24 hours old.
      const fromOutage = failingSince !== null && Date.parse(release.publishedAt ?? "") > failingSince;
      let previous = record;
      if ((byItself === "catch-up" || fromOutage) && !markedForCatchUp(record, release, pauses)) {
        previous = {
          ...(record ?? blank(release)),
          releaseId: release.id,
          createdAt: release.createdAt,
          digest: record?.digest ?? rendered.digest,
          catchUp: pauses,
        };
        await save(run, tag, previous);
      }
      await firstPost(run, release, rendered, previous, true);
      return;
    }
    // A release the app doesn't post still gets a record, so a later change
    // to its notes can be told apart from a first sighting.
    const changed = record !== undefined && record.digest !== rendered.digest;
    if (record && !changed) return;
    const seen: ReleaseRecord = {
      ...(record ?? blank(release)),
      releaseId: release.id,
      createdAt: release.createdAt,
      digest: rendered.digest,
      // Another GitHub release under this tag doesn't inherit the mark.
      catchUp: record?.releaseId === release.id ? record.catchUp : undefined,
      // Nor what was kept of the last one's ping records.
      pings: record?.releaseId === release.id ? record.pings : undefined,
    };
    // With the default setting, most releases would get this note, so none does.
    if (changed && rendered.highlights && !byItself && !run.config.followPings) {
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
async function missing(run: Home, tag: string, record: ReleaseRecord, releases: Release[]): Promise<void> {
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
  const release = await releaseByTag(run.deps, run.config.repository, tag, run.config.githubToken);
  if (release && isLive(release)) {
    record.missing = 0;
    await save(run, tag, record);
    return;
  }
  const removed = await takeDown(run, tag, record, "gone");
  if (removed) {
    log("removed_by_others", { tag, post: record.postId, removedBy: removed.removedBy ?? null });
    run.done.push(`${name(tag)} is no longer published on GitHub, and its post was already removed, so the app leaves it.`);
    await note(run, tag, record, "removed", notes.removed(tag, removed.permalink, removed.removedBy === "moderator"));
    return;
  }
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

// --- Releases Discord pinged for ----------------------------------------------

// With the default setting, a release posts by itself when AutoGPT's Discord
// announcement pinged for it: one of its ping records has "pinged" as its
// newest known status, that record is under 24 hours old (FRESH_WINDOW), and
// the release was published in the last 48 hours.
const PINGED_WINDOW = 48 * HOUR;
// A record counts only when GitHub made it this soon after the release was
// published.
const RECORD_WINDOW = 26 * HOUR;
// A release's records are read until this long after it was published, so a
// run at :07 comes after any record that can count.
const READ_WINDOW = 29 * HOUR;
// A release's records are read on every run this long after it was
// published, and after that on the run at :07 only.
const EVERY_RUN = 2 * HOUR;
// A record with no status in a known form this long after it was made is
// kept as "no known form" and not read again: the Discord job writes a
// record's status in the run that makes it, and its workflow stops the run at
// 90 minutes.
const SETTLED_AFTER = 2 * HOUR;
// No post by itself within this long of the last one.
const FLOOR = 24 * HOUR;
// A record with no status in a known form is noted this long after it was made.
const UNCONFIRMED_AFTER = 30 * MINUTE;
// With more records than this for one release, the app can't tell.
const MOST_RECORDS = 5;
// The reads of records and of their statuses a run makes, in all. The rest wait.
const PING_READS = 4;
const PINGS_DOWN =
  "GitHub didn't answer when the app checked which releases AutoGPT's Discord announcement pinged for. It tries again by itself.";

// A release with highlights and no post, for this run's ping checks.
interface Waiting {
  release: Release;
  rendered: Rendered;
  published: number;
  // Known statuses, kept and read this run, by record id.
  kept: Record<string, KeptPing>;
  // This run read a known status.
  read: boolean;
  // The release's records on this run's page, or null when it wasn't read.
  records: PingRecord[] | null;
  // The records whose statuses this run read.
  readIds: Set<number>;
  // GitHub's page of records says the app can't tell.
  cantTell: boolean;
  // When the oldest record read this run with no status in a known form was made.
  unconfirmedSince: number | null;
}

function inRecordWindow(at: number, published: number): boolean {
  return at >= published && at - published < RECORD_WINDOW;
}

// The run at :07 is the schedule's first of the hour (devvit.json), and still
// is when it starts late.
function recordsDue(published: number, now: number): boolean {
  if (now - published < EVERY_RUN) return true;
  const minute = new Date(now).getUTCMinutes();
  return minute >= 7 && minute < 22;
}

// Every one of the release's records on this run's page has a known status
// kept, or had its statuses read on this run.
function allRead(item: Waiting): boolean {
  return item.records !== null && item.records.every((record) => Object.hasOwn(item.kept, String(record.id)) || item.readIds.has(record.id));
}

// What the release's record keeps, for this GitHub release only.
function keptPings(record: ReleaseRecord, release: Release, published: number): Record<string, KeptPing> {
  if (record.releaseId !== release.id) return {};
  return Object.fromEntries(Object.entries(record.pings ?? {}).filter(([, kept]) => inRecordWindow(kept.at, published)));
}

// When the newest record that says pinged was made, or null for none.
function pingedAt(kept: Record<string, KeptPing>): number | null {
  const times = Object.values(kept)
    .filter((kept) => kept.state === "pinged")
    .map((kept) => kept.at);
  return times.length ? Math.max(...times) : null;
}

// The releases with highlights and no post, oldest first.
async function postPinged(run: Home, live: Release[], pauses: number): Promise<void> {
  const now = run.deps.now();
  const waiting: Waiting[] = [];
  for (const release of [...live].reverse()) {
    const record = run.records.get(release.tag);
    if (record?.status !== "seen") continue;
    const published = Date.parse(release.publishedAt ?? "");
    const kept = keptPings(record, release, published);
    // A release with no ping kept can post by itself only while its records are read.
    if (pingedAt(kept) === null && !(now - published < READ_WINDOW)) continue;
    const rendered = renderFor(run, release);
    if (!rendered.highlights) continue;
    waiting.push({ release, rendered, published, kept, read: false, records: null, readIds: new Set(), cantTell: false, unconfirmedSince: null });
  }
  await askGitHub(run, waiting.filter((item) => pingedAt(item.kept) === null), live);
  // As after the release list: a run that found the app paused, or posting
  // off, while these reads were under way means this one posts nothing.
  if ((await readPauses()) !== pauses) {
    log("check_voided", { reason: "paused while reading ping records" });
    run.done.push("The app was paused while it read the ping records, so no release was posted by itself.");
    return;
  }
  for (const item of waiting) await guard(run, item.release.tag, () => postIfPinged(run, item));
}

// Newest first, or, after a run that ran out of reads, from the release after
// the one it stopped at, going round.
async function readingOrder(asking: Waiting[], live: Release[]): Promise<Waiting[]> {
  const order = [...asking].reverse();
  const stoppedAt = await pingReadsStoppedAt();
  const position = new Map(live.map((release, index) => [release.tag, index]));
  const stop = stoppedAt === null ? undefined : position.get(stoppedAt);
  if (stop === undefined) return order;
  const start = order.findIndex((item) => (position.get(item.release.tag) ?? -1) > stop);
  return start <= 0 ? order : [...order.slice(start), ...order.slice(0, start)];
}

// For releases with no ping known yet, in readingOrder: the ping records on
// the release's tag when they're due, then the statuses of those with no
// known status, newest record first, PING_READS reads in all. A run that runs
// out of reads keeps the tag the next run starts after: the release it
// stopped at, or the one before it when none of that release's statuses was
// read. One that finishes them clears it, unless it passed over a waiting
// release that wasn't due. A read that fails ends this run's reads, and is
// never taken as no ping.
async function askGitHub(run: Home, asking: Waiting[], live: Release[]): Promise<void> {
  const { deps, config } = run;
  let reads = 0;
  let due = false;
  let passedOver = false;
  // The release of the run's last read.
  let last: string | null = null;
  for (const item of await readingOrder(asking, live)) {
    const { release, published } = item;
    if (!recordsDue(published, deps.now())) {
      passedOver = true;
      continue;
    }
    due = true;
    if (reads === PING_READS) {
      await setPingReadsStoppedAt(last);
      return;
    }
    const before = last;
    reads += 1;
    last = release.tag;
    let page: { items: unknown[]; full: boolean };
    try {
      page = await listPingRecords(deps, config.repository, release.tag, config.githubToken);
    } catch (error) {
      if (!(error instanceof GitHubError)) throw error;
      await pingsRefused(run, error, "ping records");
      return;
    }
    log("github_read", { read: "ping records", ...(await countRead(false)) });
    const now = deps.now();
    const own = page.items
      .map((record) => parsePingRecord(record, now))
      .filter((record): record is PingRecord => record !== null && record.tag === release.tag && record.releaseId === release.id && inRecordWindow(record.at, published));
    // Too many records, or a full page that may have left some out.
    item.cantTell = own.length > MOST_RECORDS || page.full;
    if (item.cantTell) {
      log("ping_unclear", { tag: release.tag, records: own.length, full: page.full });
      continue;
    }
    item.records = own;
    for (const record of own) {
      if (item.kept[String(record.id)]?.state === "no known form") item.unconfirmedSince = Math.min(item.unconfirmedSince ?? record.at, record.at);
    }
    const unread = own.filter((record) => !Object.hasOwn(item.kept, String(record.id))).sort((a, b) => b.id - a.id);
    for (const [index, record] of unread.entries()) {
      if (reads === PING_READS) {
        await setPingReadsStoppedAt(index === 0 ? before : last);
        return;
      }
      reads += 1;
      let statuses: unknown[];
      try {
        statuses = await readPingStatuses(deps, config.repository, record.id, config.githubToken);
      } catch (error) {
        if (!(error instanceof GitHubError)) throw error;
        await pingsRefused(run, error, "ping statuses");
        return;
      }
      log("github_read", { read: "ping statuses", ...(await countRead(false)) });
      const state = newestKnown(statuses);
      log("ping_read", { tag: release.tag, record: record.id, state });
      item.readIds.add(record.id);
      if (state) {
        item.kept[String(record.id)] = { at: record.at, state };
        item.read = true;
      } else {
        item.unconfirmedSince = Math.min(item.unconfirmedSince ?? record.at, record.at);
        if (deps.now() - record.at >= SETTLED_AFTER) {
          item.kept[String(record.id)] = { at: record.at, state: "no known form" };
          item.read = true;
        }
      }
    }
  }
  if (due && !passedOver) await setPingReadsStoppedAt(null);
}

// As for the release list: counted, and GitHub's wait kept. It marks no
// release for catch-up.
async function pingsRefused(run: Home, error: GitHubError, read: string): Promise<void> {
  const counts = await countRead(true);
  if (error.retryAt !== null) await setWaitUntil(error.retryAt);
  log("github_refused", { read, status: error.status, retryAt: error.retryAt, ...counts });
  run.done.push(PINGS_DOWN);
}

// The windows and the floor are checked here, as the post goes out.
async function postIfPinged(run: Home, item: Waiting): Promise<void> {
  const { release } = item;
  const tag = release.tag;
  let record = run.records.get(tag) as ReleaseRecord;
  if (item.read) {
    // Another GitHub release under this tag keeps nothing of the last one's.
    if (record.releaseId !== release.id) record = { ...record, releaseId: release.id, createdAt: release.createdAt, catchUp: undefined };
    record = { ...record, pings: item.kept };
    await save(run, tag, record);
  }
  const now = run.deps.now();
  const at = pingedAt(item.kept);
  if (at !== null) {
    if (now - at < FRESH_WINDOW && now - item.published < PINGED_WINDOW) {
      const last = await postedByItself();
      if (last !== null && now - last < FLOOR) {
        log("ping_waits", { tag });
        run.done.push(`${name(tag)} waits: the app posts at most one release by itself a day.`);
        return;
      }
      await firstPost(run, release, item.rendered, record, true);
      return;
    }
    if (record.note !== "missed") {
      log("ping_missed", { tag });
      run.done.push(`AutoGPT's Discord announcement pinged for ${name(tag)}, but it couldn't be posted in time, so it takes a sync.`);
    }
    await note(run, tag, record, "missed", notes.missed(tag, run.config.repository));
    return;
  }
  // A record not read this run may say pinged, so it holds the note back.
  if (item.cantTell || (allRead(item) && item.unconfirmedSince !== null && now - item.unconfirmedSince >= UNCONFIRMED_AFTER)) {
    if (record.note !== "unconfirmed") {
      log("ping_unconfirmed", { tag });
      run.done.push(`The app couldn't tell whether AutoGPT's Discord announcement pinged for ${name(tag)}, so it hasn't posted it.`);
    }
    await note(run, tag, record, "unconfirmed", notes.unconfirmed(tag, run.config.repository));
  }
}

// --- Posts --------------------------------------------------------------------

// `byItself`: the schedule posts it, not a moderator's sync.
async function firstPost(run: Home, release: Release, rendered: Rendered, previous?: ReleaseRecord, byItself = false): Promise<void> {
  const tag = release.tag;
  const { reddit } = run.deps;
  const record: ReleaseRecord = {
    ...(previous ?? blank(release)),
    releaseId: release.id,
    createdAt: release.createdAt,
    missing: 0,
    catchUp: undefined,
    note: undefined,
    pings: undefined,
  };

  // A post with this title may already be up: one made before a reinstall
  // wiped the records, or one whose answer was lost. A post another release's
  // record holds is that release's, as for a beta and a final tag of one
  // version, which share a title.
  const here = run.where.subredditName.toLowerCase();
  const taken = new Set([...run.records].filter(([other]) => other !== tag).map(([, other]) => other.postId));
  const existing = (await reddit.ownPosts(await appUsername(run))).find(
    (post) => post.subredditName.toLowerCase() === here && post.title === rendered.title && !post.crosspostOf && !taken.has(post.id),
  );
  if (existing) {
    Object.assign(record, { status: "posted", postId: existing.id, postedAt: run.deps.now(), digest: "" });
    await save(run, tag, record);
    log("adopted", { tag, post: existing.id });
    run.done.push(`Found the post for ${name(tag)} already up, and took it over.`);
    await edit(run, tag, record, rendered);
    return;
  }

  const flair = await postFlair(run);
  // From before the post, so one whose answer is lost counts too. When the
  // pending record can't be saved, nothing was sent, so the day's slot goes
  // back to what it was.
  const slot = byItself ? await postedByItself() : null;
  if (byItself) await markPostedByItself(run.deps.now());
  Object.assign(record, { status: "pending", digest: rendered.digest });
  try {
    await save(run, tag, record);
  } catch (error) {
    if (byItself) await markPostedByItself(slot);
    throw error;
  }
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

  // The app's account is new, and Reddit's filters may hold its post. A held
  // post is highlighted once a moderator approves it.
  let up = true;
  try {
    up = (await watch(run, tag, record)) !== null;
  } catch (error) {
    log("read_failed", { tag, post: postId, error: errorText(error) });
  }
  const problems = [...(flair.problem ? [flair.problem] : []), ...(await wearBotFlair(run))];
  if (up) problems.push(...(await highlight(run, tag, record)));
  if (problems.length) {
    await note(run, tag, record, "by-hand", notes.byHand(name(tag), permalinkOf(run.where.subredditName, postId), problems));
  }
}

// Reads the post, and returns it while it is up. The app never approves its
// own post: one AutoModerator or Reddit's filters hold waits for a moderator,
// and modmail hears once. Any other removal is left alone and reported, a
// moderator's removal of a held post from the mod queue included.
async function watch(run: Home, tag: string, record: ReleaseRecord): Promise<PostState | null> {
  const postId = record.postId as string;
  const post = await run.deps.reddit.readPost(postId);
  if (!post.removed) {
    if (record.held) await approved(run, tag, record);
    return post;
  }
  if (record.held && post.removedBy !== "moderator") {
    if (!record.heldNoted) await noteHeld(run, tag, record, post);
    return null;
  }
  if (heldByFilter(post)) {
    record.held = true;
    log("held", { tag, post: postId, removedBy: post.removedBy ?? null });
    run.done.push(`Reddit's filters are holding the post for ${name(tag)}, for a moderator to approve.`);
    await noteHeld(run, tag, record, post);
    return null;
  }
  Object.assign(record, { status: "removed", held: false });
  log("removed_by_others", { tag, post: postId, removedBy: post.removedBy ?? null });
  run.done.push(`The post for ${name(tag)} was removed, so the app leaves it.`);
  await note(run, tag, record, "removed", notes.removed(tag, post.permalink, post.removedBy === "moderator"));
  return null;
}

// Tells modmail the filters hold the post, once. One that didn't go out goes
// again on the next run that finds the post still held.
async function noteHeld(run: Home, tag: string, record: ReleaseRecord, post: PostState): Promise<void> {
  // A "held" cause left from an earlier hold doesn't cover this one.
  if (!record.heldNoted && record.note === "held") record.note = undefined;
  await note(run, tag, record, "held", notes.held(name(tag), post.permalink));
  record.heldNoted = record.note === "held";
  await save(run, tag, record);
}

// A moderator approved a post the filters held. It gets the highlight it
// would have had when it went up.
async function approved(run: Home, tag: string, record: ReleaseRecord): Promise<void> {
  record.held = false;
  await save(run, tag, record);
  log("approved_by_moderator", { tag, post: record.postId });
  run.done.push(`A moderator approved the post for ${name(tag)}.`);
  const problems = await highlight(run, tag, record);
  if (problems.length) {
    await note(run, tag, record, "by-hand", notes.byHand(name(tag), permalinkOf(run.where.subredditName, record.postId as string), problems));
  }
}

async function edit(run: Home, tag: string, record: ReleaseRecord, rendered: Rendered): Promise<void> {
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
async function bringBack(run: Home, tag: string, record: ReleaseRecord, rendered: Rendered): Promise<void> {
  const postId = record.postId as string;
  const back = await putBack(run, postId, record.held, false);
  Object.assign(record, { missing: 0, note: undefined });
  if (back.result === "removed") {
    // Reddit or a moderator took the post down meanwhile; the app leaves that.
    const byModerator = back.post.removedBy === "moderator";
    record.status = "removed";
    log("removed_by_others", { tag, post: postId, removedBy: back.post.removedBy ?? null });
    run.done.push(`${name(tag)} is published again, but ${byModerator ? "a moderator" : "Reddit"} removed its post, so the app leaves it.`);
    await note(run, tag, record, "removed", notes.removed(tag, back.post.permalink, byModerator));
    return;
  }
  Object.assign(record, { status: "posted", held: back.result === "held" });
  await save(run, tag, record);
  if (record.digest !== rendered.digest) {
    await run.deps.reddit.edit(postId, rendered.body);
    record.digest = rendered.digest;
    await save(run, tag, record);
  }
  log("restored", { tag, post: postId, result: back.result });
  run.done.push(
    back.result === "held"
      ? `${name(tag)} is published again. Its post waits for a moderator to approve it.`
      : `${name(tag)} is published again, so its post is back.`,
  );
}

// Removes the post as a moderator, which can be undone, and drops its
// highlight. A post a moderator or Reddit already removed is left as it is,
// and recorded as removed so the app never puts it back by itself; that post
// is returned.
async function takeDown(run: Home, tag: string, record: ReleaseRecord, status: "gone" | "removed"): Promise<PostState | null> {
  const postId = record.postId as string;
  const post = await run.deps.reddit.readPost(postId);
  const byOthers = post.removed && !heldByFilter(post) && post.removedBy !== "author";
  // A held post that is up was approved since the app last looked. One the
  // filters hold now stays held, so the app never approves it.
  record.held = post.removed && !byOthers && (record.held || heldByFilter(post));
  if (!byOthers) await run.deps.reddit.remove(postId);
  if (record.highlighted) {
    try {
      await run.deps.reddit.unhighlight(postId);
    } catch (error) {
      log("unhighlight_failed", { tag, post: postId, error: errorText(error) });
    }
    record.highlighted = false;
  }
  Object.assign(record, { status: byOthers ? "removed" : status, missing: 0 });
  await save(run, tag, record);
  return byOthers ? post : null;
}

// In place of the app's highlight on an earlier release's post, when this is
// the newest release the app has posted. A newer release's post counts even
// while it's down, so the highlight never goes back to an older release.
async function highlight(run: Home, tag: string, record: ReleaseRecord): Promise<string[]> {
  const others = [...run.records].filter(([other, r]) => other !== tag && r.postId);
  const newest = others.every(([other]) => compareVersions(versionOf(other), versionOf(tag)) < 0);
  const earlier = others.filter(([, r]) => r.highlighted);
  const result = await highlightPost(
    run,
    record.postId as string,
    earlier.map(([, r]) => r.postId as string),
    newest,
  );
  if (result.dropped) {
    for (const [other, r] of earlier) {
      r.highlighted = false;
      await save(run, other, r);
    }
  }
  if (result.highlighted) {
    record.highlighted = true;
    await save(run, tag, record);
  }
  return result.problems;
}

// --- Moderators' menu items ----------------------------------------------------

// Posts a release, or brings its post in line with the notes. No 24-hour
// limit.
export async function syncHome(base: Run, tag: string): Promise<string> {
  const run = await home(base);
  const { deps, config } = run;
  let release: Release | null;
  try {
    release = await releaseByTag(deps, config.repository, tag, config.githubToken);
  } catch (error) {
    if (!(error instanceof GitHubError)) throw error;
    log("github_refused", { status: error.status, tag });
    return "GitHub didn't answer. Try again in a few minutes.";
  }
  const record = run.records.get(tag);
  if (!release || !isLive(release)) {
    if (record?.status === "posted") {
      const removed = await takeDown(run, tag, record, "gone");
      if (removed) {
        log("removed_by_others", { tag, post: record.postId, removedBy: removed.removedBy ?? null });
        return `${name(tag)} isn't published on GitHub, and its post was already removed.`;
      }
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
}

// A sync of a release that has a post: the same post, in line with the notes,
// and up where the app may put it back.
async function restore(run: Home, release: Release, record: ReleaseRecord, rendered: Rendered): Promise<string> {
  const tag = release.tag;
  const postId = record.postId as string;
  const back = await putBack(run, postId, record.held, true);
  if (back.result === "removed") {
    record.status = "removed";
    await save(run, tag, record);
    log("sync_refused", { tag, post: postId, removedBy: back.post.removedBy ?? null });
    return `Reddit removed the post for ${name(tag)}, so the app can't put it back.`;
  }
  // A moderator approved the held post since the app last looked, so it gets
  // the highlight it would have had.
  if (record.held && back.result === "up") await approved(run, tag, record);
  const changed = record.digest !== rendered.digest;
  if (changed) await run.deps.reddit.edit(postId, rendered.body);
  Object.assign(record, {
    status: "posted",
    digest: rendered.digest,
    missing: 0,
    held: back.result === "held",
    note: undefined,
    releaseId: release.id,
    createdAt: release.createdAt,
  });
  await save(run, tag, record);
  log("synced", { tag, post: postId, result: back.result, restored: back.restored, edited: changed });
  if (back.result === "held") {
    return `The post for ${name(tag)} is waiting for a moderator to approve it in the mod queue${changed ? ". It now matches the notes" : ""}.`;
  }
  if (back.restored) return `Put the post for ${name(tag)} back${changed ? " and brought it in line with the notes" : ""}.`;
  return changed ? `Edited the post for ${name(tag)} to match the notes.` : `The post for ${name(tag)} already matches the notes.`;
}

export async function removeHome(base: Run, tag: string): Promise<string> {
  const run = await home(base);
  const record = run.records.get(tag);
  if (!record?.postId) return `No post is recorded for ${name(tag)}.`;
  if (record.status === "removed") return `The post for ${name(tag)} is already removed.`;
  const removed = await takeDown(run, tag, record, "removed");
  if (removed) {
    log("removed_by_others", { tag, post: record.postId, removedBy: removed.removedBy ?? null });
    return `The post for ${name(tag)} is already removed.`;
  }
  log("removed", { tag, post: record.postId });
  return `Removed the post for ${name(tag)}. Sync a release post puts it back.`;
}
