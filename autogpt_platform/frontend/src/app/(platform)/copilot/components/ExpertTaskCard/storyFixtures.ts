import type {
  ExpertTaskPerson,
  ExpertTaskResult,
  ExpertTaskStep,
} from "./helpers";

// Sample data for the stories, in the prototype's words.

function avatar(id: string) {
  return `/autogpt-characters/v2.1/${id}/neutral/128.webp`;
}

export const MAX: ExpertTaskPerson = {
  id: "max",
  name: "Max",
  role: "Sales Development Rep",
  avatarUrl: avatar("expert-max"),
};

export const TEAMMATES: ExpertTaskPerson[] = [
  {
    id: "remy",
    name: "Remy",
    role: "Email Marketing Manager",
    avatarUrl: avatar("expert-remy"),
  },
  {
    id: "frankie",
    name: "Frankie",
    role: "Executive Assistant",
    avatarUrl: avatar("expert-frankie"),
  },
  {
    id: "jules",
    name: "Jules",
    role: "Social Media Manager",
    avatarUrl: avatar("expert-jules"),
  },
];

export const BERLIN_TITLE = "Find 20 design agencies in Berlin";

const BERLIN_STEP_NAMES = [
  "Search for design agencies in Berlin with 5 to 50 people",
  "Check each one works with print or framing",
  "Find a named contact at each",
  "Save the list to Files",
];

export const QUOTES_TITLE = "Follow up on 10 open quotes";

const QUOTE_STEP_NAMES = [
  "Find the quotes nobody answered",
  "Write a follow-up to each person",
  "Send the follow-ups you approve",
  "Tell you who replies",
];

/** `done` steps ticked, the next one in progress, the rest to do. */
export function stepsAt(
  names: string[],
  done: number,
  next: "doing" | "failed" | "todo" = "doing",
): ExpertTaskStep[] {
  return names.map((name, index) => ({
    name,
    state: index < done ? "done" : index === done ? next : "todo",
  }));
}

export function berlinSteps(done: number) {
  return stepsAt(BERLIN_STEP_NAMES, done);
}

export function quoteSteps(done: number, next: "doing" | "todo" = "doing") {
  return stepsAt(QUOTE_STEP_NAMES, done, next);
}

export const BERLIN_RESULT: ExpertTaskResult = {
  summary:
    "20 design agencies in Berlin, each with a named contact. Nothing was sent to anyone.",
  files: [{ id: "file-berlin", name: "berlin-agencies.csv" }],
  preview: {
    rows: [
      ["Studio Farbraum", "18 people", "Lena K., Operations"],
      ["Atelier Nordufer", "9 people", "Jonas W., Founder"],
      ["Kiezwerk Design", "32 people", "Mira S., Studio manager"],
      ["Blockhaus Studio", "12 people", "Tom R., Partner"],
    ],
    more: "16 more in berlin-agencies.csv",
  },
};

export const LONG_STEPS: ExpertTaskStep[] = stepsAt(
  Array.from(
    { length: 300 },
    (_, index) => `Check the website of agency ${index + 1} of 300`,
  ),
  137,
);
