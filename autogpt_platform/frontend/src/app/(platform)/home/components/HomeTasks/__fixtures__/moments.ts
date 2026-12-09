import type { HomeTaskIdeaView, HomeTasksView } from "../types";
import {
  blogPost,
  headline,
  linkedInPost,
  quickBooks,
  refund,
  tenEmails,
} from "./cards";
import {
  berlinList,
  emptyView,
  frankie,
  jules,
  maria,
  max,
  needsYou,
  otto,
  ready,
  remy,
} from "./people";

// The prototype's moments as data, for the stories and the tests.

export const firstVisit: HomeTasksView = emptyView({
  team: [ready(otto), ready(max), ready(remy), ready(frankie)],
  starter: {
    intro:
      "Three ideas from what you told Otto. Start one and you'll have a result today.",
    starters: [
      {
        id: "s-berlin",
        expert: max,
        title: "Find 20 design agencies in Berlin",
        ask: "Want me to find 20 design agencies in Berlin that could order from you?",
        why: "Because you want more studio customers.",
        note: "Nothing is sent to anyone. You get a list.",
        gets: [
          {
            label: "Who they are",
            detail: "the agency, its size and its site",
          },
          { label: "Who to write to", detail: "a named contact at each" },
          {
            label: "Why they fit",
            detail: "the print or framing work they do",
          },
        ],
      },
      {
        id: "s-newsletter",
        expert: remy,
        title: "Draft your December newsletter",
        ask: "Want me to draft your December newsletter?",
        why: "Most repeat orders come from email.",
      },
      {
        id: "s-digest",
        expert: frankie,
        title: "A digest of yesterday's orders",
        ask: "Want me to write you a digest of yesterday's orders?",
        why: "Because checking orders is the first thing you do.",
      },
    ],
  },
});

export const nextMorning: HomeTasksView = emptyView({
  cards: [
    {
      id: "m1",
      kind: "approvals",
      label: "Email",
      expert: max,
      ask: "OK to send this first email to the 20 agencies?",
      whyNow: "Nothing is sent until you say so",
      facts: [
        { label: "To", value: "20 agencies from yesterday's list" },
        { label: "From", value: "Your own email address" },
        { label: "Sends", value: "One at a time, this morning" },
      ],
      approvals: {
        verb: "Send",
        pastVerb: "sent",
        noun: { one: "email", many: "emails" },
        listTitle: "The email Max wrote",
        parts: [
          { id: "m1-r1", title: "20 agencies", preview: { paragraphs: [] } },
        ],
      },
      actions: [
        {
          kind: "approve",
          label: "Send to all 20",
          confirmation: "Sending. Max will tell you who replies.",
        },
        { kind: "open_chat", label: "Edit first" },
      ],
      work: {
        kind: "preview",
        note: "Max fills in the name and one line about each studio.",
        sections: [
          {
            title: "The email Max wrote",
            meta: "Subject: Frames for your studio's client work",
            paragraphs: [
              "Hi Lena, I run a small framing workshop and saw Studio Farbraum's recent exhibition work.",
              "We make custom frames in 5 working days and deliver across Berlin. Could I send you a sample?",
            ],
          },
        ],
      },
    },
  ],
  team: [needsYou(max), ready(otto), ready(remy), ready(frankie)],
  finishedThisWeek: 1,
  finished: [berlinList],
});

export const busyDay: HomeTasksView = emptyView({
  cards: [quickBooks, refund, headline],
  team: [
    needsYou(frankie, 2),
    needsYou(remy),
    { expert: otto, state: "new_result" },
    { expert: max, state: "new_result" },
    { expert: maria, state: "new_result" },
    ready(jules),
  ],
  scheduled: [
    {
      id: "a3",
      expert: frankie,
      title: "Reminders for unpaid invoices",
      line: "Can't run until QuickBooks is connected",
      when: "Tomorrow 8 AM",
    },
    {
      id: "a1",
      expert: frankie,
      title: "Daily digest of new orders",
      line: "Every weekday at 9:00 AM",
      when: "Tomorrow 9 AM",
    },
  ],
  finishedThisWeek: 1,
  finished: [berlinList],
});

export const IDEAS: HomeTaskIdeaView[] = [
  {
    id: "i-posts",
    expert: jules,
    ask: "Want me to schedule the three holiday sale posts?",
    why: "The drafts are saved and nothing is scheduled",
  },
  {
    id: "i-quotes",
    expert: max,
    ask: "Want me to follow up with last week's quote requests?",
    why: "5 people have not heard back",
  },
  {
    id: "i-invoices",
    expert: frankie,
    ask: "Want me to chase the two invoices that are past due?",
    why: "Both are more than 14 days late",
  },
];

export const quietDay: HomeTasksView = emptyView({
  idea: IDEAS[0],
  team: [
    ready(otto),
    ready(jules),
    ready(max),
    { expert: frankie, state: "scheduled", nextRun: "tomorrow 9:00 AM" },
    { expert: remy, state: "scheduled", nextRun: "Friday 10:00 AM" },
    ready(maria),
  ],
  finishedThisWeek: 1,
  finished: [berlinList],
});

export const lotsWaiting: HomeTasksView = emptyView({
  cards: [tenEmails, refund, headline, linkedInPost, blogPost],
  team: [
    needsYou(jules),
    needsYou(max),
    needsYou(frankie),
    needsYou(remy),
    needsYou(maria),
    { expert: otto, state: "new_result" },
  ],
  finishedThisWeek: 1,
  finished: [berlinList],
});
