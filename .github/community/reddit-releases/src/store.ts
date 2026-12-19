import { randomUUID } from "node:crypto";
import { redis } from "@devvit/web/server";
import { MINUTE } from "./env";

// The app's Redis, private to this installation. One record per release tag;
// nothing about any redditor.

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
  // The app has approved its own post once.
  approved: boolean;
  // The cause of the last note sent to modmail about this release.
  note?: string;
}

const RECORDS = "releases";
const LOCK = "lock";
const LOCK_TTL = 5 * MINUTE;
// When a read of GitHub last worked, and whether modmail heard that it hasn't
// for a while.
const LAST_READ = "github:last-read";
const OUTAGE_NOTED = "github:outage-noted";
// How many reads GitHub answered and refused since the app was installed.
const READS = "github:reads";
const REFUSED = "github:refused";
// The app's account has put on its Bot user flair.
const BOT_FLAIR_SET = "bot-flair-set";

export async function readRecords(): Promise<Map<string, ReleaseRecord>> {
  const stored = await redis.hGetAll(RECORDS);
  return new Map(Object.entries(stored).map(([tag, json]) => [tag, JSON.parse(json) as ReleaseRecord]));
}

export async function saveRecord(tag: string, record: ReleaseRecord): Promise<void> {
  await redis.hSet(RECORDS, { [tag]: JSON.stringify(record) });
}

// One run at a time, whether it's the schedule or a moderator's menu item.
// Returns the lock's token, or null when another run holds it.
export async function takeLock(): Promise<string | null> {
  const token = randomUUID();
  await redis.set(LOCK, token, { nx: true, expiration: new Date(Date.now() + LOCK_TTL) });
  return (await redis.get(LOCK)) === token ? token : null;
}

export async function releaseLock(token: string): Promise<void> {
  if ((await redis.get(LOCK)) === token) await redis.del(LOCK);
}

export async function countRead(refused: boolean): Promise<{ reads: number; refused: number }> {
  const reads = await redis.incrBy(READS, 1);
  const refusedCount = refused ? await redis.incrBy(REFUSED, 1) : Number((await redis.get(REFUSED)) ?? 0);
  return { reads, refused: refusedCount };
}

export async function lastGoodRead(): Promise<number | null> {
  const value = await redis.get(LAST_READ);
  return value ? Number(value) : null;
}

export async function markGoodRead(now: number): Promise<void> {
  await redis.set(LAST_READ, String(now));
  await redis.del(OUTAGE_NOTED);
}

export async function startOutageClock(now: number): Promise<void> {
  await redis.set(LAST_READ, String(now), { nx: true });
}

export async function outageNoted(): Promise<boolean> {
  return Boolean(await redis.get(OUTAGE_NOTED));
}

export async function markOutageNoted(): Promise<void> {
  await redis.set(OUTAGE_NOTED, "1");
}

export async function botFlairSet(): Promise<boolean> {
  return Boolean(await redis.get(BOT_FLAIR_SET));
}

export async function markBotFlairSet(): Promise<void> {
  await redis.set(BOT_FLAIR_SET, "1");
}
