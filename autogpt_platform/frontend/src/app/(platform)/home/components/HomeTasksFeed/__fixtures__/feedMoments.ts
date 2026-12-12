import type { TaskExpert } from "@/app/api/__generated__/models/taskExpert";
import {
  approvalsCard,
  askCard,
  emailPart,
  homeFeed,
  hoursAgo,
  idea,
  member,
  taskView,
} from "./feeds";

// The prototype's week as the Home feed sends it, for the wired stories.
// Every name is made up.
export function face(id: string, name: string, role: string): TaskExpert {
  return {
    id: `expert-${id}`,
    name,
    role,
    avatar_url: `/autogpt-characters/v2.1/expert-${id}/neutral/128.webp`,
  };
}

const max = face("max", "Max", "Sales");
const frankie = face("frankie", "Frankie", "Ops");
const remy = face("remy", "Remy", "Email & Lifecycle");
const jules = face("jules", "Jules", "Social Media");
const lena = face("lena", "Lena", "SEO & Content");
const TOMORROW_9AM = new Date(hoursAgo(-18).setUTCHours(9, 0, 0, 0));

const PEOPLE = [
  "priya.nair@northlight.example",
  "tom@becker-sohn.example",
  "aiko@papercrane.example",
  "marcus@reedphoto.example",
  "sofia@ateliermarino.example",
  "jonas@kiezcoffee.example",
  "hannah@leeinteriors.example",
  "omar@haddad.example",
  "clara@nordhaus.example",
  "ben@cartertattoo.example",
];

const followUps = taskView("t-follow", {
  title: "Quote follow-ups",
  expert: max,
});

function single(id: string, expert: TaskExpert, title: string, ask: string) {
  const task = taskView(id, { expert, title });
  return approvalsCard(task, [emailPart(`${id}-1`, `${id}@client.example`)], {
    id: `approvals-${id}`,
    ask,
    created_at: hoursAgo(4),
  });
}

/** Lots waiting: 14 approvals from 5 tasks, as 5 cards. */
export const lotsWaitingFeed = homeFeed({
  cards: [
    approvalsCard(
      followUps,
      PEOPLE.map((to, index) => emailPart(`f${index}`, to)),
      { ask: "OK to send these 10 quote follow-ups?" },
    ),
    single("t-refund", frankie, "Refund", "OK to send the refund note?"),
    single("t-head", remy, "Headline", "OK to send the new headline?"),
    single("t-post", jules, "Holiday post", "OK to send the holiday post?"),
    single("t-brief", lena, "Brief", "OK to send the content brief?"),
  ],
  team: [
    member(max, "needs_you", { needs_you: 1 }),
    member(frankie, "needs_you", { needs_you: 1 }),
    member(remy, "needs_you", { needs_you: 1 }),
    member(jules, "needs_you", { needs_you: 1 }),
    member(lena, "needs_you", { needs_you: 1 }),
    member(null, "ready"),
  ],
  finished_this_week: 1,
});

const newsletter = taskView("t-news", {
  title: "December newsletter",
  expert: remy,
  status: "STUCK",
  live_status: "STUCK",
  steps: [
    { name: "Pick this month's three products", state: "done" },
    { name: "Write the newsletter", state: "done" },
    { name: "Upload it to the mailing tool", state: "failed" },
    { name: "Schedule it for Tuesday", state: "todo" },
  ],
});
const invoices = taskView("t-invoices", {
  title: "Unpaid invoices",
  expert: frankie,
  result: { sent: 9, failed: 1 },
});
const agencies = taskView("t-agencies", {
  title: "Berlin agencies",
  status: "DONE",
  live_status: "DONE",
  finished_at: hoursAgo(3),
  steps: [
    { name: "Search for design agencies in Berlin", state: "done" },
    { name: "Find a named contact at each", state: "done" },
    { name: "Save the list to Files", state: "done" },
  ],
  result: {
    summary: "20 design agencies in Berlin, each with a named contact.",
    found: "I found 20 design agencies in Berlin, each with a named contact.",
    points: [
      "Six already sell framed prints in their studios.",
      "Four list a contact for partnerships.",
    ],
    files: [{ id: "file-agencies", name: "berlin-agencies.csv" }],
  },
  result_lead:
    "I found 20 design agencies in Berlin, each with a named contact.",
  next_step: {
    ask: "Want me to look for new ones every Monday?",
    button: "Yes, every Monday",
    title: "New Berlin agencies",
    prompt: "Look for new design agencies in Berlin.",
    cron: "0 9 * * 1",
    state: "offered",
  },
});

/** A busy day: a stuck task, a question with choices and a new result. */
export const busyDayFeed = homeFeed({
  cards: [
    askCard(
      "stuck",
      newsletter,
      "I got stuck at “Upload it to the mailing tool”. Can you take a look?",
      { created_at: hoursAgo(27) },
    ),
    askCard(
      "question",
      invoices,
      "One reminder bounced. Should I try their other address?",
      { options: ["Yes, try the other address", "No, leave that one"] },
    ),
    askCard(
      "result",
      agencies,
      "I found 20 design agencies in Berlin, each with a named contact.",
      { why_now: "1 file saved" },
    ),
  ],
  team: [
    member(remy, "needs_you", { needs_you: 1 }),
    member(frankie, "needs_you", { needs_you: 1 }),
    member(max, "new_result", { new_results: 1 }),
    member(lena, "working", { working: 1, line: "Found 9 of 15" }),
    member(jules, "scheduled", { scheduled: 1, next_run_at: TOMORROW_9AM }),
    member(null, "ready"),
  ],
  finished_this_week: 2,
});

const repeat = taskView("t-repeat", {
  title: "Unpaid invoice reminders",
  expert: frankie,
  status: "SCHEDULED",
  live_status: "SCHEDULED",
  standing: "Sends reminders for invoices 7 days overdue",
  next_run_at: TOMORROW_9AM,
});

/** A quiet day: nothing needs you, one idea, more behind "Another idea". */
export const quietDayFeed = homeFeed({
  idea: idea("s-posts", "Schedule the three holiday sale posts", jules),
  other_ideas: [
    idea("s-news", "Draft your January newsletter", remy),
    idea("s-orders", "Send a digest of yesterday's orders", frankie),
  ],
  team: [
    member(null, "ready"),
    member(jules, "ready"),
    member(max, "ready"),
    member(frankie, "scheduled", { scheduled: 1, next_run_at: TOMORROW_9AM }),
    member(remy, "ready"),
    member(lena, "ready"),
  ],
  finished_this_week: 1,
  finished: [{ ...agencies, next_step: null }],
  scheduled: [repeat],
});

/** A first visit: no task yet, ideas from what the person told Otto. */
export const firstVisitFeed = homeFeed({
  idea: idea("s-berlin", "Find 20 design agencies in Berlin", max),
  other_ideas: [
    idea("s-news", "Draft your December newsletter", remy),
    idea("s-orders", "A digest of yesterday's orders", frankie),
  ],
  team: [
    member(null, "ready"),
    member(max, "ready"),
    member(remy, "ready"),
    member(frankie, "ready"),
  ],
});
