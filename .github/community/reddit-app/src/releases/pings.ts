import type { Deps } from "../env";
import { GitHubError, get } from "../github";

// AutoGPT's Discord release job records each try at its role ping as a GitHub
// deployment, a ping record, and says in the record's statuses whether the
// ping went out (`_ping_record` in .github/workflows/scripts/
// release_discord_post.py). These are the rules for which records and
// statuses count. Nothing in them is shown, logged or kept but a record's id,
// its time and the word pinged or unpinged.

export const PING_ENVIRONMENT = "discord-announcements-record";
export const PING_TASK = "discord-release-ping";
// The account that makes every record and status that counts.
const BOT = { login: "github-actions[bot]", id: 41898282, type: "Bot" };
// One page of a tag's records, and one page of each record's statuses.
export const PING_PAGE_SIZE = 100;
// A status in a known form, matched whole. Any other text isn't one.
const KNOWN_STATUS_RE = /^v1 (?:pinged [0-9]{17,20}|unpinged)$/;
const TIME_RE = /^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})$/;

export type PingState = "pinged" | "unpinged";

// A record that counts, before it's matched to a release: its id, its tag,
// its release's id and when GitHub made it.
export interface PingRecord {
  id: number;
  tag: string;
  releaseId: number;
  at: number;
}

function isId(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0;
}

function isBot(creator: unknown): boolean {
  if (typeof creator !== "object" || creator === null) return false;
  const who = creator as Record<string, unknown>;
  return who.login === BOT.login && who.id === BOT.id && who.type === BOT.type;
}

// GitHub's time for the record, when it isn't ahead of now.
function timeOf(value: unknown, now: number): number | null {
  if (typeof value !== "string" || !TIME_RE.test(value)) return null;
  const at = Date.parse(value);
  return Number.isFinite(at) && at <= now ? at : null;
}

// The payload is an object, or text that parses to one.
function releaseIdOf(payload: unknown): number | null {
  let data = payload;
  if (typeof data === "string") {
    try {
      data = JSON.parse(data);
    } catch {
      return null;
    }
  }
  if (typeof data !== "object" || data === null) return null;
  const id = (data as Record<string, unknown>).release_id;
  return typeof id === "number" ? id : null;
}

// A ping record the Discord job made, or null for anything else.
export function parsePingRecord(item: unknown, now: number): PingRecord | null {
  if (typeof item !== "object" || item === null) return null;
  const data = item as Record<string, unknown>;
  const at = timeOf(data.created_at, now);
  const releaseId = releaseIdOf(data.payload);
  if (
    !isId(data.id) ||
    data.environment !== PING_ENVIRONMENT ||
    data.task !== PING_TASK ||
    typeof data.ref !== "string" ||
    !isBot(data.creator) ||
    at === null ||
    releaseId === null
  ) {
    return null;
  }
  return { id: data.id, tag: data.ref, releaseId, at };
}

// The newest status in a known form, by the highest id, or null when none of
// them is in one.
export function newestKnown(statuses: unknown[]): PingState | null {
  let newest: { id: number; state: PingState } | null = null;
  for (const item of statuses) {
    if (typeof item !== "object" || item === null) continue;
    const data = item as Record<string, unknown>;
    if (!isId(data.id) || !isBot(data.creator) || typeof data.description !== "string" || !KNOWN_STATUS_RE.test(data.description)) {
      continue;
    }
    if (newest === null || data.id > newest.id) {
      newest = { id: data.id, state: data.description === "v1 unpinged" ? "unpinged" : "pinged" };
    }
  }
  return newest?.state ?? null;
}

// Anything but a 200 with a JSON array is a failed read.
async function readList(deps: Deps, path: string, what: string, token: string): Promise<unknown[]> {
  const { status, data } = await get(deps, path, what, token);
  if (status !== 200 || !Array.isArray(data)) throw new GitHubError(status, what);
  return data;
}

// The ping records on a release's tag, and whether GitHub filled the page,
// counted before any record is checked.
export async function listPingRecords(deps: Deps, repository: string, tag: string, token: string): Promise<{ items: unknown[]; full: boolean }> {
  const query = new URLSearchParams({ ref: tag, task: PING_TASK, environment: PING_ENVIRONMENT, per_page: String(PING_PAGE_SIZE) });
  const items = await readList(deps, `/repos/${repository}/deployments?${query}`, "ping record list", token);
  return { items, full: items.length >= PING_PAGE_SIZE };
}

// The first page of a record's statuses. `id` is a checked record id.
export async function readPingStatuses(deps: Deps, repository: string, id: number, token: string): Promise<unknown[]> {
  return readList(deps, `/repos/${repository}/deployments/${id}/statuses?per_page=${PING_PAGE_SIZE}`, "ping record read", token);
}
