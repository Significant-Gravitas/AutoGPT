import {
  approvalsCard,
  emailPart,
  homeFeed,
  idea,
  member,
  taskView,
} from "./feeds";
import {
  done,
  receipt,
  receiptFaces,
  repeats,
  trialEmptyWeekFeed,
  trialWeekFeed,
  weekFinished,
  weekScheduled,
} from "./feedReceipt";

// More of the receipt's moments, for stories: a long week, and a trial
// whose first task is under way or waits on the person. Every name is made
// up.

const { max, frankie, remy } = receiptFaces;

const HOUR_MS = 60 * 60 * 1000;
/** Friday afternoon, the day before the trial ends. */
const LATEST = new Date("2026-12-04T14:30:00Z").getTime();

/** A busy trial: more finished and more repeating than the card shows. */
export const trialLongWeekFeed = homeFeed({
  ...trialWeekFeed,
  finished_this_week: 14,
  receipt: receipt({
    finished: 14,
    scheduled: 10,
    // Newest first, as the server sends them.
    finished_tasks: [
      ...Array.from({ length: 9 }, (_, n) =>
        done(
          `long-${n}`,
          n % 2 ? remy : max,
          `Follow-up to studio ${9 - n}`,
          "Sent, and logged the reply",
          new Date(LATEST - (n * HOUR_MS) / 3),
        ),
      ),
      ...[...weekFinished].reverse(),
    ],
    scheduled_tasks: [
      ...weekScheduled,
      ...Array.from({ length: 8 }, (_, n) =>
        repeats(
          `long-r${n}`,
          frankie,
          `Stock check ${n + 1}`,
          null,
          `0 ${8 + n} * * *`,
        ),
      ),
    ],
  }),
});

/** Nothing finished yet, but the first task is being worked on now. */
export const trialUnderWayFeed = homeFeed({
  ...trialEmptyWeekFeed,
  idea: null,
  team: [
    member(null, "ready"),
    member(max, "working", { working: 1 }),
    member(remy, "ready"),
  ],
  summary: { needs_you: 0, new_results: 0, working: 1 },
  receipt: receipt({
    finished: 0,
    scheduled: 0,
    started: 1,
    finished_tasks: [],
    scheduled_tasks: [],
    starter: idea("idea-next", "Plan the January newsletter", remy),
  }),
});

/** Nothing finished yet, and the first task waits on an approval. */
export const trialFirstTaskWaitingFeed = homeFeed({
  ...trialEmptyWeekFeed,
  idea: null,
  cards: [
    approvalsCard(
      taskView("t-first", { expert: max, title: "Find 20 design studios" }),
      [emailPart("e1", "studio@example.com")],
    ),
  ],
  team: [
    member(null, "ready"),
    member(max, "needs_you", { needs_you: 1 }),
    member(remy, "ready"),
  ],
  summary: { needs_you: 1, new_results: 0, working: 0 },
  receipt: receipt({
    finished: 0,
    scheduled: 0,
    started: 1,
    finished_tasks: [],
    scheduled_tasks: [],
    starter: idea("idea-next", "Plan the January newsletter", remy),
  }),
});
