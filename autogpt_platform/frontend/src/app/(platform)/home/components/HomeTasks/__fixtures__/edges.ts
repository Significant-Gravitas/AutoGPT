import type { HomeTaskCardView, HomeTasksView } from "../types";
import { headline, quickBooks, refund, tenEmails } from "./cards";
import {
  berlinList,
  emptyView,
  frankie,
  maria,
  max,
  needsYou,
  otto,
  ready,
  remy,
} from "./people";

// The edges: no work at all, huge lists, missing pieces, long words.

export const newResults: HomeTasksView = emptyView({
  cards: [
    {
      id: "r1",
      kind: "result",
      label: "Blog ideas",
      expert: maria,
      ask: "A gift guide for framed prints leads the December ideas.",
      result: {
        lead: "A gift guide for framed prints leads the December ideas.",
        points: [
          "Ten ideas, ranked by how many people search for them.",
          "A guide to picking a frame size comes second.",
        ],
        countLine: "",
        summary: "1 file saved",
        files: [
          { id: "f1", name: "december-blog-ideas.md", meta: "Saved to Files" },
        ],
        nextStep: {
          ask: "Want me to write the gift guide first? You approve it before it goes on your blog.",
          button: "Yes, write it",
        },
      },
      work: {
        kind: "steps",
        title: "What Maria did",
        steps: [
          {
            name: "Looked at what people search for in December",
            state: "done",
          },
          { name: "Checked what your blog already covers", state: "done" },
          { name: "Ranked 10 ideas with a one-line pitch each", state: "done" },
        ],
      },
    },
    {
      id: "r2",
      kind: "result",
      label: "Follow-ups",
      expert: max,
      ask: "8 follow-ups went out; one address bounced.",
      result: {
        lead: "8 follow-ups went out; one address bounced.",
        points: [],
        countLine: "8 sent, 1 not sent",
        summary: "8 sent, 1 not sent",
        files: [{ id: "f2", name: "quote-follow-ups.md" }],
        nextStep: null,
      },
    },
  ],
  team: [
    { expert: maria, state: "new_result" },
    { expert: max, state: "new_result" },
    ready(otto),
  ],
  finishedThisWeek: 3,
  finished: [berlinList],
});

export const emptyHome: HomeTasksView = emptyView();

export const scheduledOnly: HomeTasksView = emptyView({
  team: [
    ready(otto),
    { expert: frankie, state: "scheduled", nextRun: "tomorrow 9:00 AM" },
  ],
  scheduled: [
    {
      id: "a1",
      expert: frankie,
      title: "Daily digest of new orders",
      line: "Every weekday at 9:00 AM",
      when: "Tomorrow 9 AM",
    },
  ],
});

export const stuckLongTask: HomeTaskCardView = {
  ...quickBooks,
  id: "long",
  kind: "stuck",
  label: "Price list",
  ask: "I stopped at row 297 of the price list. Can you check the file?",
  whyNow: "Stopped 10 minutes ago",
  holds: 0,
  facts: [{ label: "File", value: "price-list-2027.csv" }],
  actions: [{ kind: "custom", id: "retry", label: "Try again from row 297" }],
  work: {
    kind: "steps",
    title: "Frankie's to-do list for this task",
    steps: Array.from({ length: 300 }, (_, index) => ({
      name: `Update the price on row ${index + 1}`,
      state: index < 296 ? "done" : index === 296 ? "failed" : "todo",
    })),
  },
};

export const longTask: HomeTasksView = emptyView({
  cards: [stuckLongTask],
  team: [needsYou(frankie), ready(otto)],
});

export const noSteps: HomeTasksView = emptyView({
  cards: [
    {
      ...stuckLongTask,
      id: "nosteps",
      ask: "I could not finish the price list. Can you look?",
      work: { kind: "steps", title: "Frankie's to-do list", steps: [] },
    },
  ],
  team: [needsYou(frankie), ready(otto)],
});

export const fiftyCards: HomeTasksView = emptyView({
  cards: Array.from({ length: 50 }, (_, index) => ({
    ...refund,
    id: `many-${index + 1}`,
    label: `Refund ${index + 1}`,
    ask: `OK to refund order ${1000 + index}?`,
  })),
  team: [needsYou(frankie, 50), ready(otto)],
  finishedThisWeek: 12,
  finished: [berlinList],
});

const LONG =
  "Krankenversicherungsbeitragsrückerstattungsantragsformular for the Nordhaus Hotel and Spa";

export const longWords: HomeTasksView = emptyView({
  cards: [
    {
      ...tenEmails,
      label: "Follow-ups for the whole autumn quote backlog",
      ask: `OK to send these 10 quote follow-ups about the ${LONG} that went out before the long weekend?`,
      whyNow:
        "Waiting since the Tuesday before last, when the first quotes went out",
      expert: {
        ...max,
        name: "Maximilian Alexander von Hohenzollern-Sigmaringen",
        role: "Senior Sales Development Representative for Northern Europe",
      },
    },
    { ...headline, label: "A very long headline label for the newsletter" },
  ],
  team: [
    needsYou({ ...max, name: "Maximilian Alexander von Hohenzollern" }),
    needsYou(remy),
    {
      expert: frankie,
      state: "working",
      line: "Exporting 1,204 of 9,817 invoices",
    },
    ready(otto),
  ],
  finishedThisWeek: 2,
  finished: [{ ...berlinList, title: LONG, line: LONG }],
});

export const answeredElsewhere: HomeTasksView = emptyView({
  cards: [{ ...quickBooks, answered: "Answered elsewhere" }, refund, headline],
  team: [needsYou(frankie), needsYou(remy), ready(otto)],
});
