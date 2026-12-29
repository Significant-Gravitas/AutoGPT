import { redis } from "@devvit/web/server";
import type { PingState } from "./pings";

// The release posts' part of the app's Redis, private to each installation,
// with nothing about any redditor. Every key starts with "releases:".
// A later version must still read what these records hold.

// The home subreddit's records, one per release tag.
// seen: on GitHub, not posted. pending: about to post. unknown: the app
// can't tell whether it posted. gone: removed because the release went.
// removed: removed by a moderator, by Reddit or with the Remove menu item.
export type Status = "seen" | "pending" | "posted" | "unknown" | "gone" | "removed";

export interface ReleaseRecord {
  releaseId: number;
  // The release's created_at on GitHub, to tell a release that went from one
  // that is only older than the newest page.
  createdAt: string;
  status: Status;
  // The post as last sent; for a release not posted, as last rendered.
  digest: string;
  postId?: string;
  postedAt?: number;
  // Runs in a row the release was missing from GitHub's newest page.
  missing: number;
  // The app highlighted this post, and hasn't taken the highlight off.
  highlighted: boolean;
  // Reddit's filters held the post, and no moderator has approved it yet. The
  // app never approves it itself.
  held: boolean;
  // Modmail heard that the filters hold the post. A note that didn't go out
  // is sent again while the post stays held.
  heldNoted?: boolean;
  // The release came out while GitHub reads were failing, so it may still post
  // by itself up to 7 days after it came out. The pause count at the time:
  // a pause, or posting turned off, since then ends it.
  catchUp?: number;
  // The cause of the last note sent to modmail about this release.
  note?: string;
  // For a release not posted: the known status of each of its ping records
  // from AutoGPT's Discord job, by the record's id, with when GitHub made the
  // record. Only these are kept from a record.
  pings?: Record<string, KeptPing>;
}

export interface KeptPing {
  at: number;
  // "no known form": the record still had no status in a known form 2 hours
  // after it was made. It never counts as pinged.
  state: PingState | "no known form";
}

// Another subreddit's records, one per home post it crossposted.
// posted: up, or held for a moderator. hidden: taken down because the home
// post was removed, and put back when it returns. removed: taken down with
// the Remove menu item, or by someone else, and left down until a sync.
export interface CrosspostRecord {
  title: string;
  crosspost: string;
  status: "posted" | "hidden" | "removed";
  postedAt: number;
  highlighted: boolean;
  // As for a release's post.
  held: boolean;
  heldNoted?: boolean;
  // The cause of the last note sent to modmail about this crosspost.
  note?: string;
}

export const LOCK = "releases:lock";
const RECORDS = "releases:records";
const CROSSPOSTS = "releases:crossposts";
// When a read of GitHub last worked, with no pause or posting turned off
// since; when the current run of failed reads began; and when GitHub said to
// try again.
const LAST_READ = "releases:github:last-read";
const FAILING_SINCE = "releases:github:failing-since";
const WAIT_UNTIL = "releases:github:wait-until";
// How many times a run found the app paused or posting off. A read that
// started before one of those leaves no mark that would let a release post by
// itself late.
const PAUSES = "releases:github:pauses";
// How many reads GitHub answered and refused since the app was installed.
const READS = "releases:github:reads";
const REFUSED = "releases:github:refused";
// Notes modmail hears once, not with every release: the value is what it heard.
const NOTED = "releases:noted:";
// The app's account has put on its Bot user flair.
const BOT_FLAIR_SET = "releases:bot-flair-set";
// When the app last posted a release by itself.
const POSTED_BY_ITSELF = "releases:posted-by-itself";
// The tag the next run with ping reads due starts after, kept by the last
// run that ran out of them.
const PING_READS_STOPPED = "releases:ping-reads-stopped-at";

function parse<T>(stored: Record<string, string>): Map<string, T> {
  return new Map(Object.entries(stored).map(([key, json]) => [key, JSON.parse(json) as T]));
}

export async function readRecords(): Promise<Map<string, ReleaseRecord>> {
  return parse<ReleaseRecord>(await redis.hGetAll(RECORDS));
}

export async function saveRecord(tag: string, record: ReleaseRecord): Promise<void> {
  await redis.hSet(RECORDS, { [tag]: JSON.stringify(record) });
}

// Keyed by the home post's id.
export async function readCrossposts(): Promise<Map<string, CrosspostRecord>> {
  return parse<CrosspostRecord>(await redis.hGetAll(CROSSPOSTS));
}

export async function saveCrosspost(original: string, record: CrosspostRecord): Promise<void> {
  await redis.hSet(CROSSPOSTS, { [original]: JSON.stringify(record) });
}

export async function countRead(refused: boolean): Promise<{ reads: number; refused: number }> {
  const reads = await redis.incrBy(READS, 1);
  const refusedCount = refused ? await redis.incrBy(REFUSED, 1) : Number((await redis.get(REFUSED)) ?? 0);
  return { reads, refused: refusedCount };
}

export async function readPauses(): Promise<number> {
  return Number((await redis.get(PAUSES)) ?? 0);
}

// A read that worked ends any run of failed reads. Returns when that run
// began, or null: a release published since then still posts by itself.
// `pauses` is the count when the read started; after a pause since then, the
// read changes nothing and returns null.
export async function markGoodRead(now: number, pauses: number): Promise<number | null> {
  if ((await readPauses()) !== pauses) return null;
  const since = await redis.get(FAILING_SINCE);
  await redis.set(LAST_READ, String(now));
  await redis.del(FAILING_SINCE);
  await redis.del(WAIT_UNTIL);
  return since ? Number(since) : null;
}

// The first failed read of a run marks when the run began: at the last read
// that worked, if nothing stopped the app since, or now. Nothing is marked
// after a pause since the read started.
export async function markFailedRead(now: number, pauses: number): Promise<void> {
  if ((await readPauses()) !== pauses) return;
  if (await redis.get(FAILING_SINCE)) return;
  await redis.set(FAILING_SINCE, (await redis.get(LAST_READ)) ?? String(now));
}

// A pause, or posting turned off. What comes out before the app runs again
// wasn't held back by GitHub, so it never posts by itself late. Counting it
// also ends any release's catch-up, and voids any read already under way.
export async function forgetReads(): Promise<void> {
  await redis.incrBy(PAUSES, 1);
  await redis.del(LAST_READ);
  await redis.del(FAILING_SINCE);
}

export async function waitUntil(): Promise<number | null> {
  const value = await redis.get(WAIT_UNTIL);
  return value ? Number(value) : null;
}

export async function setWaitUntil(time: number): Promise<void> {
  await redis.set(WAIT_UNTIL, String(time));
}

export async function noted(name: string): Promise<string | null> {
  return (await redis.get(NOTED + name)) ?? null;
}

export async function setNoted(name: string, value: string | null): Promise<void> {
  if (value === null) await redis.del(NOTED + name);
  else await redis.set(NOTED + name, value);
}

export async function botFlairSet(): Promise<boolean> {
  return Boolean(await redis.get(BOT_FLAIR_SET));
}

export async function markBotFlairSet(): Promise<void> {
  await redis.set(BOT_FLAIR_SET, "1");
}

// A stored value that isn't a time reads as none.
export async function postedByItself(): Promise<number | null> {
  const value = await redis.get(POSTED_BY_ITSELF);
  const time = Number(value);
  return value && Number.isFinite(time) ? time : null;
}

export async function markPostedByItself(time: number | null): Promise<void> {
  if (time === null) await redis.del(POSTED_BY_ITSELF);
  else await redis.set(POSTED_BY_ITSELF, String(time));
}

export async function pingReadsStoppedAt(): Promise<string | null> {
  return (await redis.get(PING_READS_STOPPED)) ?? null;
}

export async function setPingReadsStoppedAt(tag: string | null): Promise<void> {
  if (tag === null) await redis.del(PING_READS_STOPPED);
  else await redis.set(PING_READS_STOPPED, tag);
}
