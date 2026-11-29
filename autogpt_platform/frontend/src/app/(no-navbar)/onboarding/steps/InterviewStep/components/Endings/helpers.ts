import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";

// The interview's endings, as the server and the voice call's flag variants
// name them, with the plain names testers pick them by.
export const ENDING_NAMES = {
  "02-profile-card": "Profile card",
  "06-coverage-ring": "Coverage ring",
} as const;

export type EndingArm = keyof typeof ENDING_NAMES;
export type EndingMode = "text" | "voice";

// The arms each mode offers, as the server's MODE_ENDINGS does.
export const MODE_ARMS: Record<EndingMode, EndingArm[]> = {
  text: ["02-profile-card", "06-coverage-ring"],
  voice: ["02-profile-card"],
};

export function endingArmOf(value: unknown): EndingArm | null {
  return typeof value === "string" && value in ENDING_NAMES
    ? (value as EndingArm)
    : null;
}

// --- A tester's pick ------------------------------------------------------

const PICK_KEY_PREFIX = "autogpt:onboarding-ending-pick:";

export function readEndingPick(mode: EndingMode): EndingArm | null {
  if (typeof window === "undefined") return null;
  try {
    const arm = endingArmOf(localStorage.getItem(`${PICK_KEY_PREFIX}${mode}`));
    return arm && MODE_ARMS[mode].includes(arm) ? arm : null;
  } catch {
    return null;
  }
}

export function saveEndingPick(mode: EndingMode, arm: EndingArm | null) {
  try {
    const key = `${PICK_KEY_PREFIX}${mode}`;
    if (arm) localStorage.setItem(key, arm);
    else localStorage.removeItem(key);
  } catch {
    // The pick lasts for this page only.
  }
}

// The pick a start carries: none unless the picker is on and something
// other than "Default" is picked.
export function endingPickBody(isPickerOn: boolean, mode: EndingMode) {
  const arm = isPickerOn ? readEndingPick(mode) : null;
  return arm ? { ending_pick: arm } : undefined;
}

// What a start carries: a tester's pick, and the closed interview the
// person asked to start over from, as the ending they saw named it.
export function startBody(
  isPickerOn: boolean,
  mode: EndingMode,
  startOverFrom: string | null,
) {
  const pick = endingPickBody(isPickerOn, mode);
  return startOverFrom
    ? { ...pick, start_over: true, start_over_from: startOverFrom }
    : pick;
}

// --- The typed interview's ending, by screen size --------------------------

// A phone gets the coverage meter, a wide screen the profile card.
export function screenEndingOf(isNarrow: boolean): EndingArm {
  return isNarrow ? "06-coverage-ring" : "02-profile-card";
}

// The typed ending on screen: a tester's pick, else the screen's.
export function typedEndingOf(
  pick: EndingArm | null,
  isNarrow: boolean,
): EndingArm {
  return pick ?? screenEndingOf(isNarrow);
}

// A typed start: what any start carries, with the screen's ending, which
// the server stamps at the close unless a pick wins.
export function typedStartBody(
  pick: EndingArm | null,
  screenEnding: EndingArm,
  startOverFrom: string | null,
) {
  return {
    ...(pick ? { ending_pick: pick } : {}),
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

// The profile card's rows, each only once something fills it.
export function profileRowsOf(details: InterviewDetails | null): ProfileRow[] {
  if (!details) return [];
  return profileSlotsOf(details).filter((row) => row.value);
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

export function profileCorrections(rows: ProfileRow[], edited: ProfileRow[]) {
  return correctionsOf(
    edited.flatMap((row, index) => {
      const before = rows[index];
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
// runs, and how much was covered once it is over.
export function meterCopy(covered: string[], isOver: boolean) {
  const left = METER_TOPICS.filter(([topic]) => !covered.includes(topic)).map(
    ([, name]) => name,
  );
  if (left.length === 0) return "All five covered";
  if (isOver) return `${METER_TOPICS.length - left.length} of 5 covered`;
  if (left.length <= 2) return `${left.length} to go: ${left.join(", ")}`;
  return `${left.length} to go, next: ${left[0]}`;
}

// --- An ending already settled --------------------------------------------

export interface SettledView {
  heading: string;
  rows: { label: string; value: string }[];
}

// What the profile card's ending shows once the interview is handed off,
// said as a statement; null when none of it can be read.
export function settledViewOf(
  arm: EndingArm,
  details: InterviewDetails | null,
): SettledView | null {
  if (arm !== "02-profile-card") return null;
  const rows = profileRowsOf(details);
  if (rows.length === 0) return null;
  return {
    heading: "Here's what Otto has",
    rows: rows.map(({ label, value }) => ({ label, value })),
  };
}

// --- The panel beside the typed chat --------------------------------------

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
): PanelState {
  if (!isOver) return "live";
  if (isReadPending) return "pending";
  if (isSettled) {
    return settledViewOf("02-profile-card", details) ? "settled" : "empty";
  }
  return profileRowsOf(details).length > 0 ? "confirm" : "empty";
}

// The ending's button is in the panel, or is on its way there: either way,
// not under the chat.
export function endsInPanel(state: PanelState | null) {
  return state === "pending" || state === "confirm" || state === "settled";
}

// The typed ending kept once the interview is over: the one on screen when
// it ended here, or the one stamped on an interview opened already over;
// null while the screen still decides.
export function keptEndingOf({
  wasOpenHere,
  shown,
  stamped,
}: {
  wasOpenHere: boolean;
  shown: EndingArm;
  stamped: EndingArm | null;
}) {
  return wasOpenHere ? shown : stamped;
}
