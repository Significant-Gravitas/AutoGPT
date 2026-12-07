import type { ChatTasksResponse } from "@/app/api/__generated__/models/chatTasksResponse";
import type { TaskView } from "@/app/api/__generated__/models/taskView";
import type { ChatRow } from "../rowFacts";

// Made-up chats and tasks for the chat task tests, in the prototype's words.

export const SESSION = "chat-max";
export const OTTO_SESSION = "chat-otto";

export const MAX = {
  id: "expert-max",
  name: "Max",
  role: "Sales",
  avatar_url: null,
};
export const SAM = {
  id: "expert-sam",
  name: "Sam",
  role: "Ops",
  avatar_url: null,
};

const CREATED = "2026-12-04T09:00:00Z";

export function taskView(overrides: Partial<TaskView> = {}): TaskView {
  return {
    id: "task-1",
    title: "Follow up on 10 open quotes",
    status: "WORKING",
    live_status: "WORKING",
    origin: "TODO_LIST",
    expert: MAX,
    session_id: SESSION,
    from_session_id: null,
    start_message_id: "row-1",
    start_sequence: 1,
    steps: [
      { name: "Find the quotes nobody answered", state: "done" },
      { name: "Write a follow-up to each person", state: "doing" },
      { name: "Send the follow-ups you approve", state: "todo" },
    ],
    steps_done: 1,
    steps_total: 3,
    standing: "Writing the follow-ups",
    waiting_on: null,
    result: null,
    next_step: null,
    approvals: [],
    skipped: false,
    seen: false,
    next_run_at: null,
    created_at: new Date(CREATED),
    updated_at: new Date(CREATED),
    finished_at: null,
    ...overrides,
  };
}

export function chatTasks(
  tasks: TaskView[] = [],
  pointers: TaskView[] = [],
  emailReachable = true,
): ChatTasksResponse {
  return { tasks, pointers, email_reachable: emailReachable };
}

export function userRow(seq: number, text: string, metadata?: unknown) {
  return {
    id: `${SESSION}-seq-${seq}`,
    role: "user",
    parts: [{ type: "text", text, state: "done" }],
    ...(metadata ? { metadata } : {}),
  } as ChatRow;
}

export function assistantRow(seq: number, text: string, metadata?: unknown) {
  return {
    id: `${SESSION}-seq-${seq}`,
    role: "assistant",
    parts: [{ type: "text", text, state: "done" }],
    ...(metadata ? { metadata } : {}),
  } as ChatRow;
}

export function wakeRow(seq: number) {
  return userRow(
    seq,
    "I answered an action that was waiting for my approval.",
    {
      held_calls_answered: true,
    },
  );
}

export function resultRow(
  seq: number,
  reviewId: string,
  outcome: "approved" | "rejected" | "failed" = "approved",
) {
  return userRow(seq, "Sent.", {
    held_call: { review_id: reviewId, tool_name: "send_email", outcome },
  });
}

/** A background job's result, which opens the Expert's next turn. */
export function backgroundRow(seq: number, text: string) {
  return assistantRow(seq, text, { background_task_stage: "followup" });
}

export function todoPart(
  todos: { content: string; status: string; activeForm?: string }[],
) {
  return {
    type: "tool-TodoWrite",
    toolCallId: "todo-live",
    state: "input-available",
    input: { todos },
  } as ChatRow["parts"][number];
}

export function handoffRow(seq: number, childSession: string) {
  return {
    id: `${OTTO_SESSION}-seq-${seq}`,
    role: "assistant",
    parts: [
      { type: "text", text: "I gave this to Max.", state: "done" },
      {
        type: "tool-handoff_to_expert",
        toolCallId: "handoff-1",
        state: "output-available",
        input: {},
        output: { status: "transferred", sub_session_id: childSession },
      },
    ],
  } as ChatRow;
}
