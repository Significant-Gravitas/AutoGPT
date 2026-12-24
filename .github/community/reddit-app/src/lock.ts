import { randomUUID } from "node:crypto";
import { redis } from "@devvit/web/server";
import { MINUTE } from "./env";

// One run of a feature at a time, whether it's the schedule or a moderator's
// menu item. Longer than any run, which Devvit stops at 30 seconds.
const LOCK_TTL = 5 * MINUTE;

// Returns the lock's token, or null when another run holds it.
export async function takeLock(key: string): Promise<string | null> {
  const token = randomUUID();
  await redis.set(key, token, { nx: true, expiration: new Date(Date.now() + LOCK_TTL) });
  return (await redis.get(key)) === token ? token : null;
}

export async function releaseLock(key: string, token: string): Promise<void> {
  if ((await redis.get(key)) === token) await redis.del(key);
}
