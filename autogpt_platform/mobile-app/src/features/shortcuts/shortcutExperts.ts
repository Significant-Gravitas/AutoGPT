import { File, Paths } from "expo-file-system";
import { hashKey, type QueryClient } from "@tanstack/react-query";
import { Platform } from "react-native";

import { roleLine } from "@/features/team/helpers";
import { expertKeys, type Expert } from "@/lib/api/experts";

// The iPhone's Shortcuts actions list your experts without opening the app.
// They read this copy of the team: ids, names and roles, never a token.
// `plugins/app-intents/swift/ExpertStore.swift` reads the same file.
const FILE_NAME = "shortcut-experts.json";
const EXPERTS_HASH = hashKey(expertKeys.list);

let lastWritten: string | null = null;

function file() {
  return new File(Paths.document, FILE_NAME);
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

async function write(experts: Expert[]) {
  const json = shortcutExpertsJSON(experts);
  if (json === lastWritten) return;
  lastWritten = json;
  try {
    await file().write(json);
  } catch {
    // The actions keep the last list; the next fetch tries again.
    lastWritten = null;
  }
}

/** Keeps the copy in step with the team list, on iPhone only. */
export function syncShortcutExperts(client: QueryClient) {
  if (Platform.OS !== "ios") return;
  client.getQueryCache().subscribe((event) => {
    if (event.type !== "updated" || event.action.type !== "success") return;
    if (event.query.queryHash !== EXPERTS_HASH) return;
    const experts = event.query.state.data;
    if (Array.isArray(experts)) void write(experts as Expert[]);
  });
}

/** At sign-out, so the next person's Shortcuts don't list the last one's team. */
export function clearShortcutExperts() {
  lastWritten = null;
  if (Platform.OS !== "ios") return;
  try {
    const target = file();
    if (target.exists) target.delete();
  } catch {
    // Nothing to remove.
  }
}
