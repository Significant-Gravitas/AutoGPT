import { requireOptionalNativeModule } from "expo";
import { File, Paths } from "expo-file-system";
import { hashKey, type QueryClient } from "@tanstack/react-query";
import { Platform } from "react-native";

import { roleLine } from "@/features/team/helpers";
import { expertKeys, type Expert } from "@/lib/api/experts";
import { sessionMark } from "@/lib/auth/token";

// The iPhone's Shortcuts actions list your experts without opening the app.
// They read this copy of the team: ids, names and roles, never a token.
// `plugins/app-intents/swift/ExpertStore.swift` reads the same file and
// gives it complete file protection, so it can't be read while locked.
const FILE_NAME = "shortcut-experts.json";
const EXPERTS_HASH = hashKey(expertKeys.list);
const native = requireOptionalNativeModule<{
  writeSnapshot(json: string): Promise<void>;
}>("AutoGPTShortcutExperts");

let lastWritten: string | null = null;
// Bumped at every sign-out: a write queued before one never lands after it.
let epoch = 0;
// One file operation at a time, so a slow write can't land after a delete.
let queue: Promise<void> = Promise.resolve();

function file() {
  return new File(Paths.document, FILE_NAME);
}

function enqueue(task: () => Promise<void> | void) {
  queue = queue.then(task).catch(() => undefined);
}

function removeFile() {
  try {
    const target = file();
    if (target.exists) target.delete();
  } catch {
    // Nothing to remove.
  }
}

export function shortcutExpertsJSON(experts: Expert[]) {
  return JSON.stringify(
    experts.map((expert) => ({
      id: expert.id,
      name: expert.name,
      role: roleLine(expert),
    })),
  );
}

function write(experts: Expert[]) {
  if (!native) return;
  const json = shortcutExpertsJSON(experts);
  const mark = sessionMark();
  // No session: a fetch that finished after a sign-out.
  if (json === lastWritten || mark === null) return;
  lastWritten = json;
  const startedIn = epoch;
  enqueue(async () => {
    if (startedIn !== epoch || sessionMark() !== mark) return;
    try {
      await native.writeSnapshot(json);
    } catch {
      // The actions keep the last list; the next fetch tries again.
      if (startedIn === epoch) lastWritten = null;
    }
  });
}

/** Keeps the copy in step with the team list, on iPhone only. */
export function syncShortcutExperts(client: QueryClient) {
  if (Platform.OS !== "ios") return;
  client.getQueryCache().subscribe((event) => {
    if (event.type !== "updated" || event.action.type !== "success") return;
    if (event.query.queryHash !== EXPERTS_HASH) return;
    const experts = event.query.state.data;
    if (Array.isArray(experts)) write(experts as Expert[]);
  });
}

/**
 * At sign-out, so the next person's Shortcuts don't list the last one's
 * team. Deletes now, and again once any write already under way is done.
 */
export function clearShortcutExperts() {
  epoch += 1;
  lastWritten = null;
  if (Platform.OS !== "ios") return;
  removeFile();
  enqueue(removeFile);
}
