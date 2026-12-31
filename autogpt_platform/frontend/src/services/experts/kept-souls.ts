import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { create } from "zustand";

interface KeptSouls {
  /** What was typed into an expert's Soul and isn't saved, by `soulKey`. */
  souls: Record<string, ExpertSoulUpdate>;
}

/** Only in memory: leaving the app or loading it anew loses it. */
export const useKeptSoulStore = create<KeptSouls>(() => ({ souls: {} }));

export function soulKey(
  userID: string | null,
  orgID: string | null,
  expertID: string,
) {
  return [userID, orgID, expertID].join("/");
}

export function keepSoul(key: string, soul: ExpertSoulUpdate) {
  useKeptSoulStore.setState(({ souls }) => ({
    souls: { ...souls, [key]: soul },
  }));
}

export function dropSoul(key: string) {
  useKeptSoulStore.setState(({ souls: { [key]: _, ...souls } }) => ({ souls }));
}

/** For a sign-out, and for a sign-in, which keeps only that person's own. */
export function forgetKeptSouls(keepUserID?: string) {
  useKeptSoulStore.setState(({ souls }) => ({
    souls: Object.fromEntries(
      Object.entries(souls).filter(
        ([key]) => keepUserID !== undefined && key.startsWith(`${keepUserID}/`),
      ),
    ),
  }));
}
