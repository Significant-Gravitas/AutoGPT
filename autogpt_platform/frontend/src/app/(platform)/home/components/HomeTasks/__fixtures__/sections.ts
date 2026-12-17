import type { HomeTasksView } from "../types";
import { tenEmails } from "./cards";
import { newResults } from "./edges";
import { emptyView, frankie, jules, max, maria, otto, remy } from "./people";

// Home with every section filled, as the mock's Home tab: one decision, two
// results, three tasks in motion and two that run every week.
export const allSections: HomeTasksView = emptyView({
  cards: [tenEmails, ...newResults.cards],
  inMotion: [
    {
      id: "m1",
      expert: max,
      title: "Outreach list of game studios",
      line: "Max is on “Find the right person at each studio”.",
      progress: { done: 2, total: 4 },
      sessionId: "chat-m1",
    },
    {
      id: "m2",
      expert: frankie,
      title: "Trial-to-paid funnel",
      line: "Frankie is on “Read last month's signups”.",
      progress: { done: 1, total: 5 },
      sessionId: "chat-m2",
    },
    {
      id: "m3",
      expert: remy,
      title: "Competitor pricing watch",
      line: "Remy is working on it.",
      progress: null,
      sessionId: "chat-m3",
    },
  ],
  scheduled: [
    {
      id: "s1",
      expert: jules,
      title: "Reddit voice-of-customer brief",
      line: "Runs on its own",
      nextRun: "Mon, 8:00 AM",
      weeksInARow: 3,
    },
    {
      id: "s2",
      expert: frankie,
      title: "Churn and trial-to-paid digest",
      line: "Sends the digest on Mondays",
      nextRun: "Mon, 9:00 AM",
      weeksInARow: 1,
    },
  ],
  team: [
    { expert: max, state: "needs_you", count: 1 },
    { expert: maria, state: "new_result", count: 1 },
    { expert: otto, state: "ready" },
    { expert: frankie, state: "working" },
    { expert: remy, state: "working" },
    { expert: jules, state: "scheduled", nextRun: "Mon, 8:00 AM" },
  ],
});
