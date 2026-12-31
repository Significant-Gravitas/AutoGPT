import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { create } from "zustand";

export type SoulField = keyof ExpertSoulUpdate;

export interface TypedField {
  text: string;
  /** What was saved when it was begun, and what the person saved since. Anything
   *  else that is saved by now is somebody else's. */
  basedOn: string[];
}

export interface KeptSoul {
  /** What was typed into an expert's Soul and isn't saved. Only the fields that
   *  were changed, so that the others stay as they are saved. */
  typed: Partial<Record<SoulField, TypedField>>;
  /** A save is on its way, also of a panel that was closed since. */
  isSaving: boolean;
}

interface KeptSouls {
  /** By `soulKey`. */
  souls: Record<string, KeptSoul>;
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

export function keepSoul(key: string, soul: KeptSoul) {
  if (Object.keys(soul.typed).length === 0) return dropSoul(key);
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
