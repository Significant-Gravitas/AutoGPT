import type { ConfirmedProfile } from "@/app/api/__generated__/models/confirmedProfile";
import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";

// The typed interview's screen layouts, as the server names them (its
// TEXT_ENDINGS). Both end on the profile card.
export type EndingArm = "02-profile-card" | "06-coverage-ring";

// What a call's start carries: the closed interview the person asked to
// start over from, as the ending they saw named it.
export function callStartBody(startOverFrom: string | null) {
  return startOverFrom
    ? { start_over: true, start_over_from: startOverFrom }
    : undefined;
}

// --- The typed interview's layout, by screen size --------------------------

// While the interview runs, a phone shows the coverage meter above the text
// box and a wide screen the profile panel beside the chat.
export function screenEndingOf(isNarrow: boolean): EndingArm {
  return isNarrow ? "06-coverage-ring" : "02-profile-card";
}

// A typed start: what any start carries, with the screen's layout, which
// the server stamps at the close.
export function typedStartBody(
  screenEnding: EndingArm,
  startOverFrom: string | null,
) {
  return {
    screen_ending: screenEnding,
    ...(startOverFrom
      ? { start_over: true, start_over_from: startOverFrom }
      : {}),
  };
}

// --- Corrections, in the person's voice -----------------------------------

const MAX_CORRECTION_CHARS = 2_000;

// What the person changed on an ending screen, as the hand-off takes it:
// one line each, null when they changed nothing.
export function correctionsOf(lines: (string | null | undefined)[]) {
  const kept = lines
    .map((line) => line?.trim())
    .filter((line): line is string => !!line);
  if (kept.length === 0) return null;
  return kept.join("\n").slice(0, MAX_CORRECTION_CHARS);
}

export function notRightCorrection(item: string) {
  return `Not right: ${item}`;
}

export function alsoCorrection(item: string) {
  return `Also: ${item}`;
}

// --- What the interview heard ---------------------------------------------

export interface ProfileRow {
  key: "work" | "customers" | "team" | "time" | "tools";
  label: string;
  value: string;
}

function joined(items: (string | null | undefined)[]) {
  return items.filter((item): item is string => !!item?.trim()).join(", ");
}

// The profile's five slots, always in this order, each empty until something
// fills it.
export function profileSlotsOf(details: InterviewDetails | null): ProfileRow[] {
  return [
    {
      key: "work",
      label: "Your work",
      value: joined([details?.business, details?.role]),
    },
    {
      key: "customers",
      label: "Your customers",
      value: details?.customers ?? "",
    },
    { key: "team", label: "Who you work with", value: details?.team ?? "" },
    {
      key: "time",
      label: "What eats your time",
      value: joined(details?.time_sinks ?? []),
    },
    {
      key: "tools",
      label: "Your tools",
      value: joined(details?.tools ?? []),
    },
  ];
}

// The id of a row's Edit or Add button, which takes focus back when its
// edit ends.
export function rowActionId(key: string) {
  return `profile-${key}-action`;
}

// The slots whose value is new or changed from one read to the next.
export function changedSlotKeys(previous: ProfileRow[], current: ProfileRow[]) {
  return current
    .filter((row) => {
      const before = previous.find((slot) => slot.key === row.key);
      return !!row.value && row.value !== (before?.value ?? "");
    })
    .map((row) => row.key);
}

// Every difference between what Otto heard and the rows as they now stand,
// matched by slot.
export function profileCorrections(heard: ProfileRow[], edited: ProfileRow[]) {
  return correctionsOf(
    edited.flatMap((row) => {
      const before = heard.find((slot) => slot.key === row.key);
      if (!before || before.value === row.value.trim()) return [];
      return [
        // A slot that was empty is only added to, never put right.
        before.value
          ? notRightCorrection(`${before.label}: ${before.value}`)
          : null,
        row.value.trim() ? alsoCorrection(`${row.label}: ${row.value}`) : null,
      ];
    }),
  );
}

// --- What the person confirmed --------------------------------------------

// What "That's me" sends: the corrections to Otto's read, and the rows the
// person confirmed, to be shown back to them.
export interface ProfileEdits {
  corrections: string;
  profile: ConfirmedProfile;
}

// The way on from the profile: "That's me" confirms it, with or without
// edits; going on from a profile that can be put right no more does not.
export type ProfileConfirm = (
  edits: ProfileEdits | null,
  isConfirmed: boolean,
) => void;

// What a finish sends: the profile's edits, and that the person confirmed
// it; nothing for every other way on.
export function finishBodyOf(edits: ProfileEdits | null, isConfirmed: boolean) {
  if (!edits && !isConfirmed) return undefined;
  return {
    ...(edits && { corrections: edits.corrections, profile: edits.profile }),
    ...(isConfirmed && { confirmed: true }),
  };
}

// The profile's five slots as the person last confirmed them, or as Otto
// heard them while they have confirmed none.
export function confirmedSlotsOf(
  details: InterviewDetails | null,
  confirmed?: ConfirmedProfile | null,
): ProfileRow[] {
  const slots = profileSlotsOf(details);
  if (!confirmed) return slots;
  return slots.map((slot) => ({
    ...slot,
    value: confirmed[slot.key] ?? slot.value,
  }));
}

export function confirmedRowsOf(
  details: InterviewDetails | null,
  confirmed?: ConfirmedProfile | null,
): ProfileRow[] {
  if (!details && !confirmed) return [];
  return confirmedSlotsOf(details, confirmed).filter((row) => row.value);
}

export function profileOf(rows: ProfileRow[]): ConfirmedProfile {
  const profile: ConfirmedProfile = {
    work: "",
    customers: "",
    team: "",
    time: "",
    tools: "",
  };
  for (const row of rows) profile[row.key] = row.value.trim();
  return profile;
}

// What "That's me" sends for rows `edited` from the `shown` ones: nothing
// when no row changed, else every difference from what Otto `heard` and
// the rows themselves. Rows set back to what Otto heard, away from an
// earlier correction, differ from nothing he heard: the corrections are
// then the differences from the rows shown.
export function profileEditsOf({
  heard,
  shown,
  edited,
}: {
  heard: ProfileRow[];
  shown: ProfileRow[];
  edited: ProfileRow[];
}): ProfileEdits | null {
  const isUnchanged = edited.every(
    (row) =>
      row.value.trim() ===
      (shown.find((slot) => slot.key === row.key)?.value ?? "").trim(),
  );
  if (isUnchanged) return null;
  const corrections =
    profileCorrections(heard, edited) ?? profileCorrections(shown, edited);
  return corrections ? { corrections, profile: profileOf(edited) } : null;
}

// --- The coverage meter ----------------------------------------------------

// The five things the interview asks about, in the order the meter names
// them, with the short names it uses.
export const METER_TOPICS = [
  ["work", "your work"],
  ["team", "who you work with"],
  ["week", "your week"],
  ["first_task", "a first task"],
  ["tools", "your tools"],
] as const;

export function coveredCount(covered: string[]) {
  return METER_TOPICS.filter(([topic]) => covered.includes(topic)).length;
}

// What the meter says beside its dots: what is left while the interview
// runs, and how much was covered once it is over. It never says what comes
// next: Otto picks that.
export function meterCopy(covered: string[], isOver: boolean) {
  const left = METER_TOPICS.filter(([topic]) => !covered.includes(topic)).map(
    ([, name]) => name,
  );
  if (left.length === 0) return "All five covered";
  if (isOver) return `${METER_TOPICS.length - left.length} of 5 covered`;
  if (left.length <= 2) return `${left.length} to go: ${left.join(", ")}`;
  return `${left.length} to go`;
}

// --- An ending already settled --------------------------------------------

export interface SettledView {
  heading: string;
  rows: { label: string; value: string }[];
}

// What the profile card's ending shows once the interview is handed off
// and can be put right no more, said as a statement: the rows the person
// confirmed, or Otto's read; null when none of it can be read.
export function settledViewOf(
  details: InterviewDetails | null,
  confirmed?: ConfirmedProfile | null,
): SettledView | null {
  const rows = confirmedRowsOf(details, confirmed);
  if (rows.length === 0) return null;
  return {
    heading: "Here's what Otto has",
    rows: rows.map(({ label, value }) => ({ label, value })),
  };
}

// --- The profile panel -----------------------------------------------------

// What the panel shows: the slots filling in while the interview runs; at
// the end, the slots while the last read is on its way, then the slots to
// confirm, the read-only view of a handed-off interview, or, with nothing
// heard, the empty slots and no button.
export type PanelState = "live" | "pending" | "confirm" | "settled" | "empty";

export function panelStateOf(
  isOver: boolean,
  isSettled: boolean,
  details: InterviewDetails | null,
  isReadPending = false,
  confirmed: ConfirmedProfile | null = null,
): PanelState {
  if (!isOver) return "live";
  if (isReadPending) return "pending";
  if (isSettled) {
    return settledViewOf(details, confirmed) ? "settled" : "empty";
  }
  return confirmedRowsOf(details, confirmed).length > 0 ? "confirm" : "empty";
}

// The ending's button is in the panel, or is on its way there: either way,
// not under the chat.
export function endsInPanel(state: PanelState | null) {
  return state === "pending" || state === "confirm" || state === "settled";
}
