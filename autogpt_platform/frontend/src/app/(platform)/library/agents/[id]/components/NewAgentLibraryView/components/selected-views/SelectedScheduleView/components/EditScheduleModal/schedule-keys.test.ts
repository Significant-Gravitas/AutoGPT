import { CredentialsMetaInputType } from "@/app/api/__generated__/models/credentialsMetaInputType";
import type { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import { expect, test } from "vitest";
import {
  checkKeysAgain,
  followScheduleKeys,
  type ScheduleKeysForm,
  setPickerKey,
  setUserKey,
  startScheduleKeysForm,
  takePickerKeys,
} from "./schedule-keys";
import {
  getDeletedKeysNotice,
  getKeysSave,
  KEYS_MOVED_ERROR,
  KEYS_UNREAD_ERROR,
  KEYS_VERSION_ERROR,
  PENDING_KEYS_ERROR,
} from "./schedule-keys-notices";

// Three key fields, each of its own provider; the last one is optional
const FIELDS = ["a", "b", "c"];
const REQUIRED = ["a", "b"];
const SCHEMAS = Object.fromEntries(
  FIELDS.map((field) => [field, { credentials_provider: [field] }]),
);
const SEEDS = 500;
const MAX_STEPS = 40;

// A key id by field; a field left out has no key
type IDs = Record<string, string>;
// What the user, or a picker, set a field to; null is no key
type Picks = Record<string, string | null>;

/**
 * What the dialog should do, worked out apart from the form: the schedule's
 * keys as the server holds them, the ones the form last checked, and the
 * user's and the pickers' changes since.
 */
interface Model {
  stored: IDs;
  // null: to be checked again, as after Try again
  checked: IDs | null;
  // Keys deleted since the dialog opened, and the fields the last check found
  // on one
  gone: Set<string>;
  deleted: Set<string>;
  unread: boolean;
  // The version's fields are read; not while another version loads, or after
  // its read failed
  versionRead: boolean;
  picks: Picks;
  pending: Picks;
}

// A save as the test reads it: the keys it sends, or what kind of error
// holds it, or nothing for a save that leaves the keys alone
type Expected =
  | { credentials: IDs }
  | { error: string }
  | Record<string, never>;

const ERROR_KINDS: Record<string, string> = {
  [KEYS_UNREAD_ERROR]: "unread",
  [KEYS_VERSION_ERROR]: "version",
  [KEYS_MOVED_ERROR]: "moved",
  [PENDING_KEYS_ERROR]: "pending",
};

test("a save sends the schedule's keys as they are now with the user's picks over them, or says why it can't", () => {
  for (let seed = 1; seed <= SEEDS; seed += 1) {
    runSequence(seed);
  }
});

test("the deleted-keys notice counts keys by id: one key on several fields is one, and two keys that share a name are two", () => {
  // Two fields of one provider, as their pickers title them
  const fields = { primary: "firecrawl", backup: "firecrawl" };

  expect(
    getDeletedKeysNotice(
      [
        { field: "primary", id: "key-1", name: "Personal" },
        { field: "backup", id: "key-1", name: "Personal" },
      ],
      fields,
    ),
  ).toBe(
    "A key this schedule uses was deleted: Personal. Choose another key for Firecrawl credentials below.",
  );
  expect(
    getDeletedKeysNotice(
      [
        { field: "primary", id: "key-1", name: "Personal" },
        { field: "backup", id: "key-2", name: "Personal" },
      ],
      fields,
    ),
  ).toBe(
    "Keys this schedule uses were deleted: Personal. Choose other keys for Firecrawl credentials below.",
  );
});

function runSequence(seed: number) {
  const random = mulberry32(seed);
  const log: string[] = [`seed ${seed}`];
  const model: Model = {
    stored: randomIDs(random, {}),
    checked: null,
    gone: new Set(),
    deleted: new Set(),
    unread: false,
    versionRead: true,
    picks: {},
    pending: {},
  };
  model.checked = { ...model.stored };
  let schedule = scheduleWith(model.stored);
  let form = startScheduleKeysForm(schedule, []);
  log.push(`open on ${JSON.stringify(model.stored)}`);

  for (let step = 0; step < MAX_STEPS; step += 1) {
    const event = pickEvent(random, model);
    if (event === "refetch") {
      model.stored = randomIDs(random, model.stored);
      schedule = scheduleWith(model.stored);
      log.push(`refetch ${JSON.stringify(model.stored)}`);
    } else if (event === "answer") {
      model.unread = random() < 0.15;
      deleteKeysElsewhere(random, model);
      model.deleted = model.unread
        ? new Set()
        : new Set(
            Object.keys(model.stored).filter((field) =>
              model.gone.has(model.stored[field]),
            ),
          );
      for (const field of Object.keys(model.pending)) {
        const moved = model.checked?.[field] !== model.stored[field];
        if (!model.checked || moved || model.deleted.has(field)) {
          delete model.pending[field];
        }
      }
      model.checked = { ...model.stored };
      form = followScheduleKeys(
        form,
        schedule,
        [...model.deleted].map((field) => ({
          field,
          id: model.stored[field],
          name: field,
        })),
        model.unread,
      );
      log.push(
        `answer deleted=${[...model.deleted].join(",")} unread=${model.unread}`,
      );
      expect(idsOf(form.credentials), log.join("\n")).toEqual(shown(model));
    } else if (event === "pick" || event === "picker") {
      const field = FIELDS[Math.floor(random() * FIELDS.length)];
      // A picker lists only keys that exist
      const id = random() < 0.2 ? null : liveKey(random, field, model.gone);
      const key = id === null ? undefined : keyOf(field, id);
      if (event === "pick") {
        model.picks[field] = id;
        delete model.pending[field];
        form = setUserKey(form, field, key);
      } else {
        delete model.picks[field];
        if ((id ?? undefined) !== model.stored[field]) {
          model.pending[field] = id;
        } else {
          delete model.pending[field];
        }
        form = setPickerKey(form, field, key, schedule);
      }
      log.push(`${event} ${field}=${id}`);
    } else if (event === "take") {
      Object.assign(model.picks, model.pending);
      model.pending = {};
      form = takePickerKeys(form);
      log.push("take the keys shown");
    } else if (event === "retry") {
      model.checked = null;
      form = checkKeysAgain(form);
      log.push("try again");
    } else if (event === "version") {
      model.versionRead = !model.versionRead;
      log.push(
        model.versionRead
          ? "the version's fields show"
          : "another version loads",
      );
    } else {
      const expected = expectedSave(model);
      log.push(`save, expecting ${JSON.stringify(expected)}`);
      expect(
        describeSave(form, schedule, model.versionRead),
        log.join("\n"),
      ).toEqual(expected);
      if ("error" in expected) continue;
      if ("credentials" in expected) {
        checkSavedKeysReadBack(form, expected.credentials, log);
      }
      return;
    }
  }
}

// The schedule comes back with the keys just saved, as the dialog closes: the
// form shows them and has nothing more to save
function checkSavedKeysReadBack(
  form: ScheduleKeysForm,
  saved: IDs,
  log: string[],
) {
  const schedule = scheduleWith(saved);
  const readBack = followScheduleKeys(form, schedule, []);
  log.push("the saved schedule is read back");
  expect(idsOf(readBack.credentials), log.join("\n")).toEqual(saved);
  expect(describeSave(readBack, schedule, true), log.join("\n")).toEqual({});
}

function expectedSave(model: Model): Expected {
  const changed = Object.entries(model.picks).some(
    ([field, id]) => (id ?? undefined) !== model.stored[field],
  );
  if (!changed) return {};
  if (!model.versionRead) return { error: "version" };
  if (model.unread) return { error: "unread" };
  if (!model.checked || !sameIDs(model.checked, model.stored)) {
    return { error: "moved" };
  }
  if (Object.keys(model.pending).length > 0) return { error: "pending" };
  const saved = withPicks(liveKeys(model), model.picks);
  if (REQUIRED.some((field) => !saved[field])) return { error: "choose" };
  return { credentials: saved };
}

// What the fields show once the form follows the schedule's keys
function shown(model: Model) {
  return withPicks(withPicks(liveKeys(model), model.picks), model.pending);
}

// The schedule's keys that still exist
function liveKeys(model: Model): IDs {
  return Object.fromEntries(
    Object.entries(model.stored).filter(([field]) => !model.deleted.has(field)),
  );
}

function withPicks(ids: IDs, picks: Picks): IDs {
  const next = { ...ids };
  for (const [field, id] of Object.entries(picks)) {
    if (id === null) delete next[field];
    else next[field] = id;
  }
  return next;
}

function describeSave(
  form: ScheduleKeysForm,
  schedule: GraphExecutionJobInfo,
  versionRead: boolean,
): Expected {
  const { credentials, error } = getKeysSave(
    form,
    schedule,
    versionRead ? { fields: SCHEMAS, requiredFields: REQUIRED } : null,
  );
  if (credentials) return { credentials: idsOf(credentials) };
  if (error === undefined) return {};
  if (error.startsWith("Choose a key for ")) return { error: "choose" };
  return { error: ERROR_KINDS[error] ?? error };
}

function pickEvent(random: () => number, model: Model) {
  const isChecking = !model.checked || !sameIDs(model.checked, model.stored);
  // The fields show while the keys could be read and the version's fields
  // are; the keys' Try again shows otherwise, and only while no check runs
  const hidden = model.unread || !model.versionRead;
  const events = [
    ["refetch", 2],
    ["answer", isChecking ? 3 : 0],
    ["pick", hidden ? 0 : 3],
    ["picker", hidden ? 0 : 2],
    ["take", hidden ? 0 : 1],
    ["retry", model.unread && model.versionRead && !isChecking ? 1 : 0],
    ["version", 1],
    ["save", 1],
  ] as const;
  const total = events.reduce((sum, [, weight]) => sum + weight, 0);
  let roll = random() * total;
  for (const [event, weight] of events) {
    roll -= weight;
    if (roll < 0) return event;
  }
  return "save";
}

// The schedule's keys after a change elsewhere: each field may move to
// another key, or to none
function randomIDs(random: () => number, ids: IDs): IDs {
  const next: IDs = {};
  for (const field of FIELDS) {
    const roll = random();
    if (roll < 0.15) continue;
    next[field] =
      roll < 0.5 || !ids[field] ? randomKey(random, field) : ids[field];
  }
  return next;
}

function randomKey(random: () => number, field: string) {
  return `${field}${Math.floor(random() * 3)}`;
}

function liveKey(random: () => number, field: string, gone: Set<string>) {
  const id = randomKey(random, field);
  return gone.has(id) ? null : id;
}

// Another tab deletes some of the schedule's keys, though none the dialog
// shows as a pick: a picker lets go of a key that's gone by itself
function deleteKeysElsewhere(random: () => number, model: Model) {
  const shownAsPicks = new Set(
    [...Object.values(model.picks), ...Object.values(model.pending)].filter(
      (id) => id !== null,
    ),
  );
  for (const id of Object.values(model.stored)) {
    if (!shownAsPicks.has(id) && random() < 0.15) model.gone.add(id);
  }
}

function sameIDs(left: IDs, right: IDs) {
  return JSON.stringify(sorted(left)) === JSON.stringify(sorted(right));
}

function sorted(ids: IDs) {
  return Object.fromEntries(
    Object.entries(ids).sort(([a], [b]) => a.localeCompare(b)),
  );
}

function idsOf(keys: Record<string, { id: string }>): IDs {
  return Object.fromEntries(
    Object.entries(keys).map(([field, key]) => [field, key.id]),
  );
}

function keyOf(field: string, id: string) {
  return {
    id,
    provider: field,
    type: CredentialsMetaInputType.api_key,
    title: `Key ${id}`,
  };
}

function scheduleWith(ids: IDs): GraphExecutionJobInfo {
  return {
    id: "schedule-1",
    name: "Morning scrape",
    user_id: "user-1",
    graph_id: "graph-1",
    graph_version: 1,
    cron: "0 9 * * *",
    next_run_time: "2030-01-15T09:00:00Z",
    input_data: {},
    input_credentials: Object.fromEntries(
      Object.entries(ids).map(([field, id]) => [field, keyOf(field, id)]),
    ),
  };
}

// A small seeded generator, so a failing sequence replays from its seed
function mulberry32(seed: number) {
  let state = seed >>> 0;
  return function next() {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}
