import type { HomeTaskCardView } from "../types";
import { frankie, jules, maria, max, remy } from "./people";

const PEOPLE: [string, string][] = [
  ["Priya Nair", "Northlight Gallery"],
  ["Tom Becker", "Becker & Sohn"],
  ["Aiko Tanaka", "Paper Crane Prints"],
  ["Marcus Reed", "Reed Photography"],
  ["Sofia Marino", "Atelier Marino"],
  ["Jonas Weber", "Kiez Coffee"],
  ["Hannah Lee", "Lee Interiors"],
  ["Omar Haddad", "Haddad Architects"],
  ["Clara Jensen", "Nordhaus Hotel"],
  ["Ben Carter", "Carter Tattoo Studio"],
];

export const tenEmails: HomeTaskCardView = {
  id: "b1",
  kind: "approvals",
  label: "10 emails",
  expert: max,
  ask: "OK to send these 10 quote follow-ups?",
  whyNow: "Waiting since yesterday",
  facts: [
    { label: "To", value: "10 people with a quote and no reply" },
    { label: "From", value: "Your own email address" },
  ],
  approvals: {
    verb: "Send",
    pastVerb: "sent",
    noun: { one: "email", many: "emails" },
    listTitle: "The 10 emails Max wrote",
    note: "Untick any you do not want sent. Pick a name to read that email.",
    parts: PEOPLE.map(([name, company], index) => ({
      id: `b1-r${index + 1}`,
      title: name,
      subtitle: company,
      preview: {
        meta: `To ${name}, ${company}`,
        paragraphs: [
          `Hi ${name.split(" ")[0]}, checking in on the framing quote I sent on Monday. The price holds until Friday. Want me to keep a slot for ${company}?`,
        ],
      },
    })),
  },
};

export const refund: HomeTaskCardView = {
  id: "n1",
  kind: "approvals",
  label: "Refund",
  expert: frankie,
  ask: "OK to refund Brightline Studio $240?",
  whyNow: "A customer is waiting",
  facts: [
    { label: "Customer", value: "Brightline Studio" },
    { label: "Order", value: "$240, paid Oct 28" },
    { label: "They asked", value: "31 minutes ago" },
  ],
  approvals: {
    verb: "Refund",
    pastVerb: "sent",
    noun: { one: "refund", many: "refunds" },
    listTitle: "The refund",
    parts: [
      {
        id: "n1-r1",
        title: "Brightline Studio",
        preview: { paragraphs: ["$240 back to the card it was paid with."] },
      },
    ],
  },
  actions: [
    {
      kind: "approve",
      label: "Refund $240",
      confirmation: "Refund sent to Brightline Studio.",
    },
    {
      kind: "decline",
      label: "Not yet",
      confirmation: "Frankie is holding the refund.",
    },
  ],
  work: {
    kind: "preview",
    sections: [
      {
        title: "The email",
        meta: "Dana at Brightline Studio, 31 minutes ago",
        paragraphs: [
          "Two of the frames in our October order arrived cracked. Could we get a refund for the order? Photos attached.",
        ],
      },
      {
        title: "Frankie's reply, sent when you approve",
        paragraphs: [
          "Hi Dana, sorry about the frames. I have refunded the full $240 to your card. It should show up in 3 to 5 business days.",
        ],
      },
    ],
  },
};

export const headline: HomeTaskCardView = {
  id: "n2",
  kind: "question",
  label: "Headline",
  expert: remy,
  ask: "Which headline should the December newsletter go out with?",
  whyNow: "Goes out Thursday at 9:00 AM",
  choices: [
    { id: "h1", label: "Your December order deadlines, in one place" },
    { id: "h2", label: "Three things to do before the holidays" },
    { id: "h3", label: "A short thank-you, and what's coming in January" },
  ],
  work: {
    kind: "preview",
    sections: [
      {
        title: "The draft",
        meta: "December newsletter, goes out Thursday 9:00 AM",
        paragraphs: [
          "Order by December 16 for delivery before the holidays. Custom frames need until December 9.",
          "We are closed December 24 to January 1. Orders placed in that week ship from January 2.",
          "Thank you for a great year. New sizes arrive in January.",
        ],
      },
    ],
  },
};

export const quickBooks: HomeTaskCardView = {
  id: "n3",
  kind: "setup",
  label: "QuickBooks",
  expert: frankie,
  ask: "Can you connect QuickBooks?",
  whyNow: "Holding up 2 tasks",
  holds: 2,
  facts: [
    { label: "Unblocks now", value: "Export of last year's invoices" },
    { label: "Unblocks tomorrow", value: "Unpaid invoice reminders, 8:00 AM" },
  ],
  actions: [{ kind: "custom", id: "connect", label: "Connect QuickBooks" }],
  work: {
    kind: "steps",
    title: "Frankie's to-do list for this task",
    note: "The export picks up from step 2 as soon as QuickBooks is connected.",
    steps: [
      { name: "Listed what your accountant needs", state: "done" },
      { name: "Could not open QuickBooks: not connected", state: "failed" },
      { name: "Export the invoices", state: "todo" },
      { name: "Save one spreadsheet to Files", state: "todo" },
    ],
  },
};

function waitingSteps(done: string[], now: string, next: string[] = []) {
  return [
    ...done.map((name) => ({ name, state: "done" as const })),
    { name: now, state: "doing" as const },
    ...next.map((name) => ({ name, state: "todo" as const })),
  ];
}

export const linkedInPost: HomeTaskCardView = {
  id: "j1",
  kind: "approvals",
  label: "LinkedIn post",
  expert: jules,
  ask: "OK to post the first holiday sale draft on LinkedIn?",
  whyNow: "Planned for tomorrow at 9:00 AM",
  facts: [
    { label: "Posts to", value: "Your company page" },
    { label: "When", value: "Tomorrow, 9:00 AM" },
  ],
  actions: [
    { kind: "approve", label: "Post it" },
    { kind: "decline", label: "Not yet" },
  ],
  approvals: {
    verb: "Post",
    pastVerb: "posted",
    noun: { one: "post", many: "posts" },
    listTitle: "The post",
    parts: [
      {
        id: "j1-r1",
        title: "Holiday sale, post 1",
        preview: { paragraphs: [] },
      },
    ],
  },
  work: {
    kind: "steps",
    title: "Jules's to-do list for this task",
    note: "Jules posts only the first draft. The other two wait for you.",
    steps: waitingSteps(
      ["Read the sale details", "Wrote three drafts"],
      "Waiting for your OK on the first one",
      ["Post it tomorrow at 9:00 AM"],
    ),
  },
};

export const blogPost: HomeTaskCardView = {
  id: "g1",
  kind: "approvals",
  label: "Blog post",
  expert: maria,
  ask: "OK to publish the December gift guide on your blog?",
  whyNow: "Asked 2 hours ago",
  facts: [
    { label: "Publishes to", value: "Your blog" },
    { label: "Length", value: "About 900 words" },
  ],
  actions: [
    { kind: "approve", label: "Publish it" },
    { kind: "decline", label: "Not yet" },
  ],
  approvals: {
    verb: "Publish",
    pastVerb: "published",
    noun: { one: "post", many: "posts" },
    listTitle: "The post",
    parts: [
      {
        id: "g1-r1",
        title: "December gift guide",
        preview: { paragraphs: [] },
      },
    ],
  },
  work: {
    kind: "steps",
    title: "Maria's to-do list for this task",
    note: "Maria publishes it as soon as you say so.",
    steps: waitingSteps(
      ["Picked the topic with the most searches", "Wrote the guide"],
      "Waiting for your OK to publish",
    ),
  },
};
