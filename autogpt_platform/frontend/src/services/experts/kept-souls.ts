import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { create } from "zustand";

export type SoulField = keyof ExpertSoulUpdate;

interface TypedField {
  text: string;
  /** What was saved when it was begun, or what the person saved last. */
  basedOn: string;
  /** It was sent just like this, so no word follows a space at its end. */
  isSent?: boolean;
}

/** What is known of one expert's Soul.
 *
 *  There is one answer to what the server has, the newest: of every read and
 *  every save that went through, as the server gave it. A read that failed says
 *  nothing. And there is one rule for when typed text goes: no save is on its
 *  way, and the server is known to have it. Otherwise only the person throws it
 *  away. */
export interface SoulState {
  saved: { soul: ExpertSoulUpdate; at: number } | null;
  /** What was typed and isn't saved: only the fields that were changed. */
  typed: Partial<Record<SoulField, TypedField>>;
  /** The saves on their way, each with what it sent, and whether it has been the
   *  only one all the time. */
  sent: { saveID: number; soul: ExpertSoulUpdate; isAlone: boolean }[];
  /** Two saves were on their way at once. Their answers don't tell which of them
   *  the server did last. It waits for the next read after both that succeeds, or
   *  for a save that was alone. */
  isOrderUnknown: boolean;
  /** How many panels show it. */
  panels: number;
}

/** A save has a number of its own, which its answer names. */
export type SoulEvent =
  | { type: "opened" | "closed" | "cancelled" }
  | { type: "read"; soul: ExpertSoulUpdate; at: number }
  | { type: "typed"; field: SoulField; text: string }
  | { type: "sent"; saveID: number; soul: ExpertSoulUpdate }
  | { type: "refused"; saveID: number }
  | {
      type: "saved";
      saveID: number;
      /** The server's answer: it saves a field without the spaces around it. */
      soul: ExpertSoulUpdate;
      at: number;
    };

export const UNKNOWN_SOUL: SoulState = {
  saved: null,
  typed: {},
  sent: [],
  isOrderUnknown: false,
  panels: 0,
};

export function nextSoul(state: SoulState, event: SoulEvent): SoulState {
  const next = apply(state, event);
  return next === state ? state : settle(next);
}

function apply(state: SoulState, event: SoulEvent): SoulState {
  const { saved, typed, sent, panels } = state;
  switch (event.type) {
    case "opened":
      return { ...state, panels: panels + 1 };
    case "closed":
      return { ...state, panels: Math.max(0, panels - 1) };
    case "cancelled":
      return { ...state, typed: {} };
    case "read":
      // A page may still show what it read earlier.
      if (saved && event.at <= saved.at) return state;
      return {
        ...state,
        saved: { soul: soulOf(event.soul), at: event.at },
        isOrderUnknown: state.isOrderUnknown && sent.length > 0,
      };
    case "typed": {
      if (!saved) return state;
      const { field, text } = event;
      const basedOn = typed[field]?.basedOn ?? saved.soul[field];
      return { ...state, typed: { ...typed, [field]: { text, basedOn } } };
    }
    case "sent":
      return {
        ...state,
        sent: [
          ...sent.map((save) => ({ ...save, isAlone: false })),
          {
            saveID: event.saveID,
            soul: event.soul,
            isAlone: sent.length === 0,
          },
        ],
        isOrderUnknown: state.isOrderUnknown || sent.length > 0,
        typed: mapTyped(typed, (field, kept) => ({
          ...kept,
          isSent: kept.text === event.soul[field],
        })),
      };
    case "refused":
      return sent.some(({ saveID }) => saveID === event.saveID)
        ? { ...state, sent: without(sent, event.saveID) }
        : state;
    case "saved": {
      // One that isn't known any more, forgotten on sign-out, changes nothing.
      const save = sent.find(({ saveID }) => saveID === event.saveID);
      if (!save) return state;
      const soul = soulOf(event.soul);
      return {
        ...state,
        saved: { soul, at: event.at },
        sent: without(sent, event.saveID),
        isOrderUnknown: state.isOrderUnknown && !save.isAlone,
        typed: mapTyped(typed, (field, kept) => ({
          ...kept,
          basedOn: soul[field],
        })),
      };
    }
  }
}

function without(sent: SoulState["sent"], saveID: number) {
  return sent.filter((save) => save.saveID !== saveID);
}

// Exactly while it is typed in an open panel, where a word may follow the space.
// Trimmed once it was sent or the panel is closed, as the server saves it
// without the spaces around it.
function settle(state: SoulState): SoulState {
  const { saved, typed, sent, isOrderUnknown, panels } = state;
  if (!saved || sent.length > 0 || isOrderUnknown) return state;
  return {
    ...state,
    typed: mapTyped(typed, (field, kept) => {
      const isSaved =
        panels > 0 && !kept.isSent
          ? kept.text === saved.soul[field]
          : kept.text.trim() === saved.soul[field].trim();
      return isSaved ? null : kept;
    }),
  };
}

/** What stands in the fields, and what a save sends. */
export function soulToShow({ saved, typed }: SoulState) {
  if (!saved) return null;
  const soul = { ...saved.soul };
  for (const [field, { text }] of entries(typed)) soul[field] = text;
  return soul;
}

export function isSoulWaiting({ typed }: SoulState) {
  return entries(typed).length > 0;
}

/** Somebody else saved a field that the person had begun to change. */
export function hasSoulClash({ saved, typed, sent }: SoulState) {
  if (!saved) return false;
  return entries(typed).some(([field, { text, basedOn }]) =>
    [text, basedOn, ...sent.map(({ soul }) => soul[field])].every(
      (own) => own.trim() !== saved.soul[field].trim(),
    ),
  );
}

export function soulOf(expert: ExpertSoulUpdate): ExpertSoulUpdate {
  return {
    name: expert.name,
    identity: expert.identity,
    voice_preferences: expert.voice_preferences,
    boundaries: expert.boundaries,
  };
}

function entries(typed: SoulState["typed"]) {
  return Object.entries(typed) as [SoulField, TypedField][];
}

function mapTyped(
  typed: SoulState["typed"],
  change: (field: SoulField, kept: TypedField) => TypedField | null,
): SoulState["typed"] {
  return Object.fromEntries(
    entries(typed).flatMap(([field, kept]) => {
      const changed = change(field, kept);
      return changed ? [[field, changed]] : [];
    }),
  );
}

interface KeptSouls {
  /** Whose they are. A session that only dropped leaves them alone: the same
   *  person goes on, also in an open panel. */
  ownerID: string | null;
  /** By `soulKey`. */
  souls: Record<string, SoulState>;
}

/** Only in memory: leaving the app or loading it anew loses it. */
export const useKeptSoulStore = create<KeptSouls>(() => ({
  ownerID: null,
  souls: {},
}));

/** Each organization has its own. */
export function soulKey(orgID: string | null, expertID: string) {
  return [orgID, expertID].join("/");
}

export function getSoul(key: string) {
  return useKeptSoulStore.getState().souls[key] ?? UNKNOWN_SOUL;
}

export function tellSoul(key: string, event: SoulEvent) {
  const before = getSoul(key);
  const soul = nextSoul(before, event);
  if (soul === before) return;
  useKeptSoulStore.setState(({ souls }) => ({
    souls: { ...souls, [key]: soul },
  }));
}

/** For a sign-out, and for a sign-in, which keeps only that person's own. */
export function forgetKeptSouls(signedInID: string | null = null) {
  const { ownerID } = useKeptSoulStore.getState();
  if (signedInID !== null && signedInID === ownerID) return;
  useKeptSoulStore.setState({ ownerID: signedInID, souls: {} });
}
