import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import type {
  KeptSoul,
  SoulField,
  TypedField,
} from "@/services/experts/kept-souls";

export function soulOf(expert: ExpertSoulUpdate): ExpertSoulUpdate {
  return {
    name: expert.name,
    identity: expert.identity,
    voice_preferences: expert.voice_preferences,
    boundaries: expert.boundaries,
  };
}

/** What stands in the fields: what is saved, under what was typed. */
export function withTyped(saved: ExpertSoulUpdate, kept: KeptSoul | null) {
  const soul = { ...saved };
  for (const [field, { text }] of typedFields(kept)) soul[field] = text;
  return soul;
}

/** Something was typed that the server doesn't have, or won't once the save on
 *  its way is done. */
export function isWaiting(kept: KeptSoul | null, saved: ExpertSoulUpdate) {
  return typedFields(kept).some(
    ([field, { text }]) => kept?.isSaving || !isSavedAs(text, saved[field]),
  );
}

/** Somebody else saved a field that the person had begun to change. */
export function hasClash(kept: KeptSoul | null, saved: ExpertSoulUpdate) {
  return typedFields(kept).some(([field, { text, basedOn }]) =>
    [text, ...basedOn].every((known) => !isSavedAs(known, saved[field])),
  );
}

export function typedFields(kept: KeptSoul | null) {
  return Object.entries(kept?.typed ?? {}) as [SoulField, TypedField][];
}

/** The server saves a field without the spaces around it. */
export function isSavedAs(sent: string, saved: string) {
  return sent.trim() === saved.trim();
}

/** What a query was answered since its panel opened. Before that, and when it
 *  couldn't be read, the page has it as new. */
export function newestOf<T>(
  query: { isFetchedAfterMount: boolean; isError: boolean },
  answer: T,
) {
  return query.isFetchedAfterMount && !query.isError ? answer : undefined;
}
