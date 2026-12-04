import type { ExpertIdentity } from "@/app/api/__generated__/models/expertIdentity";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { ChatRow } from "./rowFacts";

// Sample chats for the stories, in the prototype's words.

export const MAX_CHAT = "story-chat-max";
export const OTTO_CHAT = "story-chat-otto";

function avatar(id: string) {
  return `/autogpt-characters/v2.1/${id}/neutral/128.webp`;
}

export const ROSTER: ExpertIdentity[] = [
  ["expert-max", "Max", "Sales"],
  ["expert-remy", "Remy", "Email & Lifecycle"],
  ["expert-frankie", "Frankie", "Ops"],
].map(([id, name, role]) => ({
  id,
  name,
  role,
  avatar_url: avatar(id),
  is_archived: false,
}));

export const MAX = {
  id: "expert-max",
  name: "Max",
  role: "Sales",
  avatar_url: avatar("expert-max"),
};

const NOW = new Date("2026-12-04T09:00:00Z");

export function storyTask(overrides: Partial<TaskView> = {}): TaskView {
  return {
    id: "story-task",
    title: "Follow up on 10 open quotes",
    status: "WORKING",
    live_status: "WORKING",
    origin: "TODO_LIST",
    expert: MAX,
    session_id: MAX_CHAT,
    start_sequence: 0,
    start_message_id: "row-0",
    steps: [
      { name: "Find the quotes nobody answered", state: "done" },
      { name: "Write a follow-up to each person", state: "doing" },
      { name: "Send the follow-ups you approve", state: "todo" },
      { name: "Tell you who replies", state: "todo" },
    ],
    standing: "Writing a follow-up to each of the 10",
    approvals: [],
    created_at: NOW,
    updated_at: NOW,
    ...overrides,
  };
}

function row(
  session: string,
  seq: number,
  role: "user" | "assistant",
  text: string,
  metadata?: unknown,
): ChatRow {
  return {
    id: `${session}-seq-${seq}`,
    role,
    parts: [{ type: "text", text, state: "done" }],
    ...(metadata ? { metadata } : {}),
  } as ChatRow;
}

export const MAX_ASK = "Can you follow up on the quotes nobody answered?";

export const MAX_ROWS = [
  row(MAX_CHAT, 0, "user", MAX_ASK),
  row(MAX_CHAT, 1, "assistant", "I need one thing from you to keep going."),
];

export const MAX_LATER_ROWS = [
  ...MAX_ROWS,
  row(
    MAX_CHAT,
    2,
    "user",
    "Different topic: how fast should I promise to answer a new quote request?",
  ),
  row(
    MAX_CHAT,
    3,
    "assistant",
    "One working day is a safe promise for a shop your size.",
  ),
  row(MAX_CHAT, 4, "user", "I answered an action that was waiting.", {
    held_calls_answered: true,
  }),
  row(MAX_CHAT, 5, "user", "Sent.", {
    held_call: { review_id: "story-review", tool_name: "send_email" },
  }),
  row(
    MAX_CHAT,
    6,
    "assistant",
    "All 10 are sent. I'll tell you here when someone replies.",
  ),
];

export const OTTO_ROWS: ChatRow[] = [
  row(OTTO_CHAT, 0, "user", "What's a good length for an email subject line?"),
  row(
    OTTO_CHAT,
    1,
    "assistant",
    "Aim for 6 to 9 words, about 40 characters, so it isn't cut off on a phone.",
  ),
  row(
    OTTO_CHAT,
    2,
    "user",
    "Can someone follow up with yesterday's quote requests?",
  ),
  {
    id: `${OTTO_CHAT}-seq-3`,
    role: "assistant",
    parts: [
      {
        type: "text",
        text: "I gave this to Max. You'll get a message when the drafts are ready to review.",
        state: "done",
      },
      {
        type: "tool-handoff_to_expert",
        toolCallId: "story-handoff",
        state: "output-available",
        input: {},
        output: { status: "transferred", sub_session_id: MAX_CHAT },
      },
    ],
  } as ChatRow,
];

export const STORY_PEOPLE = [
  ["story-review", "Dana", "dana@example.com"],
  ["story-review-2", "Priya", "priya@example.com"],
  ["story-review-3", "Tom", "tom@example.com"],
] as const;

/** One of the quote follow-ups waiting to be sent, as the gate saves it. */
export function storyReview(
  [id, name, email]: (typeof STORY_PEOPLE)[number] = STORY_PEOPLE[0],
): PendingHumanReviewModel {
  const node = "copilot-node-gate-send_email";
  return {
    node_exec_id: `${node}:${id}`,
    node_id: node,
    user_id: "story-user",
    session_id: MAX_CHAT,
    graph_exec_id: null,
    graph_id: null,
    graph_version: null,
    payload: {
      tool: "send_email",
      arguments: {
        to: [email],
        subject: "Your quote from last week",
        body: `Hi ${name}, I wanted to check you got the quote we sent last Tuesday.`,
      },
      clipped: [],
      fields: [
        { key: "to", label: "To" },
        { key: "subject", label: "Subject" },
        { key: "body", label: "Body" },
      ],
      tool_call_id: `call-${id}`,
      turn: 1,
      mode: "ask_first",
      subject: {
        kind: "tool",
        key: "send_email",
        name: "Send email",
        effect: "external",
        irreversible: true,
      },
      reason:
        "Ask First is on for this chat, so this action needs your approval.",
      reason_kind: "mode",
      chat_rules_allowed: ["allow", "judge"],
      headline: { ask: "Send email", object: name, object_key: "to" },
    },
    instructions: "send_email",
    editable: false,
    status: "WAITING",
    created_at: NOW,
  };
}
