import Storage from "expo-sqlite/kv-store";

/**
 * What was left in each chat's composer, kept on the phone so it is still
 * there after a restart. One saved map, newest first, so a sign-out clears
 * every draft with one removal.
 */
const STORAGE_KEY = "autogpt.chatDrafts";
const MAX_DRAFTS = 50;
// Typing writes at most this often; leaving the chat writes at once.
const SAVE_DELAY_MS = 400;

type Drafts = Record<string, string>;

let drafts: Drafts | null = null;
let saveTimer: ReturnType<typeof setTimeout> | null = null;

/** The chat's draft, or "" when it has none. */
export function readDraft(sessionID: string) {
  return loaded()[sessionID] ?? "";
}

/** Keeps the text as the chat's draft; empty text removes it. */
export function saveDraft(sessionID: string, text: string) {
  const others = { ...loaded() };
  delete others[sessionID];
  // Newest first, so the cap drops the drafts left longest ago.
  drafts = text.trim() ? { [sessionID]: text, ...others } : others;
  saveTimer ??= setTimeout(flushDrafts, SAVE_DELAY_MS);
}

/** Writes a waiting save now. */
export function flushDrafts() {
  if (saveTimer !== null) clearTimeout(saveTimer);
  saveTimer = null;
  if (drafts === null) return;
  const kept = Object.fromEntries(Object.entries(drafts).slice(0, MAX_DRAFTS));
  try {
    Storage.setItemSync(STORAGE_KEY, JSON.stringify(kept));
  } catch {
    // The draft stays in memory for this run of the app.
  }
}

/** At sign-out: no draft outlives the account that typed it. */
export function clearAllDrafts() {
  if (saveTimer !== null) clearTimeout(saveTimer);
  saveTimer = null;
  drafts = {};
  try {
    Storage.removeItemSync(STORAGE_KEY);
  } catch {
    // Nothing more to do; the next save overwrites it.
  }
}

function loaded(): Drafts {
  drafts ??= readStored();
  return drafts;
}

function readStored(): Drafts {
  try {
    const parsed: unknown = JSON.parse(Storage.getItemSync(STORAGE_KEY) ?? "{}");
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    return Object.fromEntries(
      Object.entries(parsed).filter(
        (entry): entry is [string, string] => typeof entry[1] === "string",
      ),
    );
  } catch {
    return {};
  }
}
