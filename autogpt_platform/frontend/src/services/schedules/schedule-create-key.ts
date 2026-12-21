import type { ScheduleCreationRequest } from "@/app/api/__generated__/models/scheduleCreationRequest";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { createSafeStorage } from "@/services/storage/safe-storage";
import { v4 as uuidv4 } from "uuid";

// A schedule create carries a key that the server makes the schedule's id. A
// retry of the same create sends the same key, so when an earlier attempt was
// applied but its answer was lost, the server answers with that schedule
// instead of adding a second one that would run, and charge, again.
//
// The key is kept in sessionStorage under a hash of the create and the user,
// so a retry after a reload still sends it, a changed create gets a key of its
// own, and another account signed in to the same tab never inherits it.
// Where the browser blocks storage it lives in memory, so only until a reload.

type StorageKey = `schedule-create:${string}`;

const storage = createSafeStorage<StorageKey>("session");

// Refused for good: the key is taken by a different create (409), or the
// account may not create it (403). A retry must start over with a new key.
const FINAL_REFUSALS = new Set([403, 409]);

interface ScheduleCreate {
  graphId: string;
  data: ScheduleCreationRequest;
}

interface Args {
  userId: string | undefined;
  create: ScheduleCreate;
}

// During an upgrade, several timings can share one unresolved request ID.
// Only an acknowledgement tells us which one the server actually created.
function aliasesFor(key: string): StorageKey {
  return `schedule-create:aliases:${key}`;
}

function aliases(key: string) {
  return (storage.get(aliasesFor(key)) ?? "")
    .split(",")
    .filter((slot): slot is StorageKey =>
      /^schedule-create:[a-z0-9]+$/.test(slot),
    );
}

// Earlier Library builds shortened a saved recommendation to the fields the
// picker could represent. A lost response can leave that request in this tab.
// Reuse its ID so a committed create returns a conflict instead of silently
// scheduling a second workflow. Never use the old timing for a new request.
export function withLibraryScheduleCreateKey(
  args: Args,
  recommendation?: string | null,
): ScheduleCreate {
  const { userId, create } = args;
  const slot = slotFor(args);
  if (
    recommendation &&
    create.data.cron === recommendation &&
    !storage.get(slot)
  ) {
    const previous = previousLibraryCron(recommendation);
    if (previous && previous !== recommendation) {
      const oldSlot = slotFor({
        userId,
        create: { ...create, data: { ...create.data, cron: previous } },
      });
      const pending = storage.get(oldSlot);
      // Only join an existing request once. A linked slot with no key was
      // refused or replaced. Keep that fact for the lifetime of this ID.
      const linked = new Set(pending ? aliases(pending) : []);
      if (!linked.has(slot)) {
        const key = pending ?? uuidv4({});
        linked.add(oldSlot);
        linked.add(slot);
        storage.set(aliasesFor(key), [...linked].join(","));
        // An older picker can read only the old timing after a rollback.
        if (!pending) storage.set(oldSlot, key);
        storage.set(slot, key);
      }
    }
  }
  return withScheduleCreateKey(args);
}

// Mirror the old picker only to locate a pending ID. It took the first
// numeric part of each time field, or the default time when either was absent.
function previousLibraryCron(cron: string): string | undefined {
  const [minute, hour, day, month, weekday] = cron.trim().split(/\s+/);
  if (!weekday) return;
  const list = (value: string) =>
    value
      .split(",")
      .map((part) => Number.parseInt(part, 10))
      .filter(Number.isFinite)
      .toSorted((a, b) => a - b)
      .join(",");
  const m = Number.parseInt(minute, 10);
  const h = Number.parseInt(hour, 10);
  const time = Number.isFinite(m) && Number.isFinite(h) ? `${m} ${h}` : "0 9";
  const interval = (field: string) => Number.parseInt(field.slice(2), 10);
  if (day === "*" && month === "*" && weekday === "*") {
    if (hour === "*" && minute === "*") return "* * * * *";
    if (hour === "*" && minute.startsWith("*/"))
      return `*/${interval(minute)} * * * *`;
    if (hour === "*" && !minute.includes("/")) return `${m} * * * *`;
    if (minute === "0" && hour.startsWith("*/"))
      return `0 */${interval(hour)} * * *`;
    return `${time} * * *`;
  }
  if (day === "*" && month === "*") {
    const days = list(weekday);
    if (days) return `${time} * * ${days}`;
    return;
  }
  if (weekday !== "*" || day === "*") return;
  if (month !== "*") {
    if (list(month)) return `${time} 1 ${list(month)} *`;
    return;
  }
  if (day.startsWith("*/") && !minute.includes("/") && !hour.includes("/"))
    return `${time} */${interval(day)} * *`;
  if (list(day)) return `${time} ${list(day)} * *`;
}

export function withScheduleCreateKey({
  userId,
  create,
}: Args): ScheduleCreate {
  const slot = slotFor({ userId, create });
  // uuidv4({}) rather than crypto.randomUUID, which is missing on plain HTTP.
  const key = storage.get(slot) ?? uuidv4({});
  storage.set(slot, key);
  return { ...create, data: { ...create.data, schedule_id: key } };
}

// Called with the create's answer. Success or a final refusal drops the key;
// anything else (a 503, a timeout, a lost connection) keeps it for the retry.
// Other 4xx answers keep it too: nothing was made, and the same create may
// still go through unchanged, e.g. once a slot is freed at the limit.
// A late answer leaves alone a key a newer attempt has taken since.
export function forgetScheduleCreateKey({
  userId,
  create,
  error,
}: Args & { error?: unknown }) {
  if (error !== undefined && !isFinalRefusal(error)) return;
  const slot = slotFor({ userId, create });
  const key = create.data.schedule_id;
  if (!key || storage.get(slot) !== key) return;
  storage.clean(slot);
  const linked = aliases(key);
  if (!linked.length) return;
  if (error !== undefined) {
    // A conflict may mean one of the other requests already committed.
    // Preserve their retry ID but never borrow it again for this attempt.
    return;
  }
  for (const other of linked) {
    if (storage.get(other) === key) storage.clean(other);
  }
  storage.clean(aliasesFor(key));
}

function isFinalRefusal(error: unknown) {
  return error instanceof ApiError && FINAL_REFUSALS.has(error.status);
}

function slotFor({ userId, create }: Args): StorageKey {
  const { schedule_id: _key, ...request } = create.data;
  const graphId = create.graphId;
  return `schedule-create:${hash(sortedJSON({ userId, graphId, request }))}`;
}

// Object keys sorted, so the same create hashes alike however its form state
// was assembled.
function sortedJSON(value: unknown): string {
  return JSON.stringify(value, (_, item: unknown) =>
    item && typeof item === "object" && !Array.isArray(item)
      ? Object.fromEntries(
          Object.keys(item)
            .sort()
            .map((key) => [key, (item as Record<string, unknown>)[key]]),
        )
      : item,
  );
}

// cyrb53, synchronous: crypto.subtle is missing on plain HTTP too. It keeps
// the create's inputs out of the storage key.
function hash(text: string): string {
  let h1 = 0xdeadbeef;
  let h2 = 0x41c6ce57;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ code, 2654435761);
    h2 = Math.imul(h2 ^ code, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507);
  h1 ^= Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507);
  h2 ^= Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(36);
}
