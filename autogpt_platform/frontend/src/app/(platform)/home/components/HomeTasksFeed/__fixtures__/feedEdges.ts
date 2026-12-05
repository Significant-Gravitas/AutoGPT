import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import { busyDayFeed, lotsWaitingFeed } from "./feedMoments";
import {
  askCard,
  homeFeed,
  hoursAgo,
  member,
  NOW,
  remy,
  taskView,
} from "./feeds";

// The feeds behind the stories of what an answer can come back to: a
// failure, an answer given elsewhere first, rows no card asks.

const [emails, ...rest] = lotsWaitingFeed.cards ?? [];

/** The feed read again after Home's answer met one given elsewhere: the
 *  ten emails were answered in the chat. */
export const emailsAnsweredElsewhereFeed = homeFeed({
  ...lotsWaitingFeed,
  cards: rest,
});

/** Read again after one of the ten was answered in the chat. */
export const oneEmailAnsweredElsewhereFeed = homeFeed({
  ...lotsWaitingFeed,
  cards: [{ ...emails, approvals: (emails.approvals ?? []).slice(1) }, ...rest],
});

const [stuck, question, result] = busyDayFeed.cards ?? [];

/** A stuck task that got part of the way: its card says how far. */
export const stuckPartWayFeed = homeFeed({
  ...busyDayFeed,
  cards: [
    {
      ...stuck,
      task: { ...stuck.task, result: { sent: 9, failed: 1 } },
    },
    question,
  ],
});

/** A finished task with its one next step, alone in front. */
export const nextStepFeed = homeFeed({
  ...busyDayFeed,
  cards: [result],
  team: busyDayFeed.team,
});

const books = taskView("t-books", { title: "Monthly books" });

/** What else needs you that no card asks, under a card and alone. */
export const attentionItems: HomeAttentionItem[] = [
  {
    id: "approval-invoices",
    kind: "approval",
    priority: "high",
    title: "Approve the invoice run",
    description: "A workflow is waiting on your decision.",
    why_it_matters: "The run is paused until you decide.",
    primary_action: { label: "Review", href: "/library" },
    created_at: hoursAgo(2),
    review: {
      node_exec_id: "node-exec-invoices",
      graph_exec_id: "graph-exec-invoices",
      graph_id: "graph-invoices",
      graph_version: 1,
      user_id: "user-1",
      payload: {},
      editable: false,
      status: "WAITING",
      created_at: NOW,
    },
  },
  {
    id: "credits",
    kind: "credits",
    priority: "high",
    title: "You're running low on credits",
    description: "Top up so your team can keep working.",
    why_it_matters: "Nothing runs without credits.",
    primary_action: { label: "Top up", href: "/profile/credits" },
    created_at: hoursAgo(1),
  },
];

export const attentionUnderCardFeed = homeFeed({
  cards: [askCard("question", books, "Which bank account are the books in?")],
  attention: attentionItems,
});

export const attentionOnlyFeed = homeFeed({ attention: attentionItems });

const headline = taskView("t-headline", {
  title: "December newsletter",
  expert: remy,
  steps: [
    { name: "Pulled this month's updates from your notes", state: "done" },
    { name: "Wrote the draft", state: "done" },
    { name: "Waiting for you to pick a headline", state: "doing" },
    { name: "Schedule it for Thursday 9:00 AM", state: "todo" },
  ],
});

/** The prototype's question with choices, in front: one pick answers it. */
export const questionWithChoicesFeed = homeFeed({
  cards: [
    askCard(
      "question",
      headline,
      "Which headline should the December newsletter go out with?",
      {
        options: [
          "Your December order deadlines, in one place",
          "Three things to do before the holidays",
          "A short thank-you, and what's coming in January",
        ],
        context: [
          "Here's the draft:",
          "Order by **December 16** for delivery before the holidays. Custom frames need until December 9.",
          "We are closed December 24 to January 1. Orders placed in that week ship from January 2.",
          "Thank you for a great year. New sizes arrive in January.",
        ].join("\n\n"),
        created_at: hoursAgo(3),
      },
    ),
  ],
  team: [member(remy, "needs_you", { needs_you: 1 }), member(null, "ready")],
});

/** A question whose choices are long, unbroken links: each wraps inside its
 *  button, on a phone too. */
export const longChoicesFeed = homeFeed({
  cards: [
    askCard("question", headline, "Which link goes in the footer?", {
      options: [
        "https://brightline-studio.example/holiday-sale-2026/order-deadlines",
        "orders-and-returns-team@brightline-studio.example",
      ],
      created_at: hoursAgo(3),
    }),
  ],
  team: [member(remy, "needs_you", { needs_you: 1 }), member(null, "ready")],
});
