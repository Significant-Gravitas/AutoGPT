import { describe, expect, test } from "vitest";
import { placeTasks } from "../placement";
import {
  OTTO_SESSION,
  SAM,
  SESSION,
  assistantRow,
  handoffRow,
  taskView,
  todoPart,
  userRow,
  wakeRow,
} from "./fixtures";

const ROWS = [
  userRow(0, "What's a good subject line length?"),
  assistantRow(1, "Six to nine words."),
  userRow(2, "Can you follow up on the quotes nobody answered?"),
  assistantRow(3, "I need one thing from you to keep going."),
  wakeRow(4),
  assistantRow(5, "All 10 are sent."),
];

function place(overrides = {}) {
  return placeTasks({
    rows: ROWS,
    sessionId: SESSION,
    tasks: [],
    pointers: [],
    hasMore: false,
    ...overrides,
  });
}

describe("placeTasks", () => {
  test("a task's card follows the reply to the message that started it", () => {
    const task = taskView({ start_sequence: 2 });
    const placement = place({ tasks: [task] });
    expect(placement.after.get(`${SESSION}-seq-3`)).toEqual([
      { view: task, kind: "task", filesAbove: [] },
    ]);
    expect(placement.trailing).toEqual([]);
  });

  test("before the reply comes, the card follows the message itself", () => {
    const task = taskView({ start_sequence: 2 });
    const placement = place({ rows: ROWS.slice(0, 3), tasks: [task] });
    expect(placement.after.get(`${SESSION}-seq-2`)).toHaveLength(1);
  });

  test("a start older than the loaded messages waits until they load", () => {
    const task = taskView({ start_sequence: 0 });
    const placement = place({
      rows: ROWS.slice(2),
      tasks: [task],
      hasMore: true,
    });
    expect(placement.after.size).toBe(0);
    expect(placement.trailing).toEqual([]);
    expect(placement.shown.has(task.id)).toBe(false);
  });

  test("a task with no start message goes where the chat was when it began", () => {
    const task = taskView({
      start_sequence: null,
      start_message_id: null,
      created_at: new Date("2026-12-04T09:05:00Z"),
    });
    const turnStats = new Map([
      [`${SESSION}-seq-2`, { createdAt: "2026-12-04T09:00:00Z" }],
      [`${SESSION}-seq-3`, { createdAt: "2026-12-04T09:01:00Z" }],
      [`${SESSION}-seq-5`, { createdAt: "2026-12-04T09:10:00Z" }],
    ]);
    const placement = place({ tasks: [task], turnStats });
    expect(placement.after.get(`${SESSION}-seq-3`)).toHaveLength(1);
  });

  test("a task started by the person's saved row id is found by that id", () => {
    const task = taskView({
      start_sequence: null,
      start_message_id: "db-row-2",
    });
    const turnStats = new Map([
      [`${SESSION}-seq-2`, { rawMessageId: "db-row-2" }],
    ]);
    const placement = place({ tasks: [task], turnStats });
    expect(placement.after.get(`${SESSION}-seq-3`)).toHaveLength(1);
  });

  test("a pointer follows the reply that handed the work over", () => {
    const pointer = taskView({ id: "task-p", session_id: "chat-child" });
    const rows = [
      { ...userRow(0, "Can someone follow up?"), id: `${OTTO_SESSION}-seq-0` },
      handoffRow(1, "chat-child"),
    ];
    const placement = placeTasks({
      rows,
      sessionId: OTTO_SESSION,
      tasks: [],
      pointers: [pointer],
      hasMore: false,
    });
    expect(placement.after.get(`${OTTO_SESSION}-seq-1`)).toEqual([
      { view: pointer, kind: "pointer", filesAbove: [] },
    ]);
  });

  test("a task given to someone else shows the new owner's pointer in its place", () => {
    const moved = new Date("2026-12-04T10:00:00Z");
    const old = taskView({
      status: "CANCELLED",
      live_status: "CANCELLED",
      start_sequence: 2,
      finished_at: moved,
    });
    const pointer = taskView({
      id: "task-2",
      expert: SAM,
      session_id: "chat-sam",
      from_session_id: SESSION,
      created_at: moved,
    });
    const placement = place({ tasks: [old], pointers: [pointer] });
    expect(placement.after.get(`${SESSION}-seq-3`)).toEqual([
      { view: pointer, kind: "pointer", filesAbove: [] },
    ]);
    expect(placement.shown.has(old.id)).toBe(false);
  });

  test("a pointer moved twice shows only its newest owner", () => {
    const first = new Date("2026-12-04T10:00:00Z");
    const second = new Date("2026-12-04T11:00:00Z");
    const pointers = [
      taskView({
        id: "p1",
        session_id: "chat-child",
        status: "CANCELLED",
        finished_at: first,
      }),
      taskView({
        id: "p2",
        session_id: "chat-b",
        status: "CANCELLED",
        created_at: first,
        finished_at: second,
      }),
      taskView({ id: "p3", session_id: "chat-c", created_at: second }),
    ];
    const rows = [handoffRow(1, "chat-child")];
    const placement = placeTasks({
      rows,
      sessionId: OTTO_SESSION,
      tasks: [],
      pointers,
      hasMore: false,
    });
    expect(
      placement.after.get(`${OTTO_SESSION}-seq-1`)?.map((c) => c.view.id),
    ).toEqual(["p3"]);
  });

  test("while its first reply runs, the card follows that reply, not an earlier one", () => {
    // A chat that began with a plain question: its saved rows are dated, the
    // message that started the task and its reply are still live, under the
    // ids the stream gave them, until the reply ends.
    const rows = [
      userRow(0, "What are two and two?"),
      assistantRow(1, "Four."),
      {
        ...userRow(2, "Now put this week's numbers together."),
        id: "live-ask",
      },
      {
        ...assistantRow(3, "I will put the numbers together."),
        id: "live-reply",
      },
    ];
    const turnStats = new Map([
      [`${SESSION}-seq-0`, { createdAt: "2026-12-04T08:00:00Z" }],
      [`${SESSION}-seq-1`, { createdAt: "2026-12-04T08:01:00Z" }],
    ]);
    const task = taskView({ start_sequence: 2, start_message_id: "db-row-2" });
    const placement = place({ rows, tasks: [task], turnStats });
    expect([...placement.after.keys()]).toEqual(["live-reply"]);
    expect(placement.after.get("live-reply")).toHaveLength(1);
    expect(placement.trailing).toEqual([]);
  });

  // A message sent while the reply runs is drawn as a promoted bubble that
  // splits the live reply in two. The server takes the newest message typed
  // before the to-do list as the task's start.
  function midReplyRows(listAfterSecondMessage: boolean) {
    const plan = todoPart([
      { content: "Put the numbers together", status: "in_progress" },
    ]);
    function reply(id: string, text: string, withList: boolean) {
      const row = assistantRow(0, text);
      return { ...row, id, parts: withList ? [...row.parts, plan] : row.parts };
    }
    return [
      userRow(0, "What are two and two?"),
      assistantRow(1, "Four."),
      { ...userRow(2, "Now put this week's numbers together."), id: "live-a" },
      reply("live-reply-1", "Sure.", !listAfterSecondMessage),
      { ...userRow(4, "Use the sales sheet."), id: "promoted-b" },
      reply("live-reply-2", "Using the sales sheet.", listAfterSecondMessage),
    ];
  }

  test("a message sent mid-reply, before the to-do list came, is the start the card follows", () => {
    const task = taskView({ start_sequence: 6, start_message_id: "db-row-6" });
    const placement = place({ rows: midReplyRows(true), tasks: [task] });
    expect([...placement.after.keys()]).toEqual(["live-reply-2"]);
  });

  test("a message sent mid-reply after the to-do list came does not move the card", () => {
    const task = taskView({ start_sequence: 2, start_message_id: "db-row-2" });
    const placement = place({ rows: midReplyRows(false), tasks: [task] });
    expect([...placement.after.keys()]).toEqual(["live-reply-1"]);
  });

  test("an older live message kept on the page does not stand in for the newest one", () => {
    // A message the server took but never saved stays on the page after the
    // rows are read again; the next message is the one that started the task.
    const rows = [
      userRow(0, "What are two and two?"),
      assistantRow(1, "Four."),
      { ...userRow(2, "And three and three?"), id: "promoted-kept" },
      { ...userRow(2, "Now put this week's numbers together."), id: "live-a" },
      { ...assistantRow(3, "I will put them together."), id: "live-reply" },
    ];
    const task = taskView({ start_sequence: 2, start_message_id: "db-row-2" });
    const placement = place({ rows, tasks: [task] });
    expect([...placement.after.keys()]).toEqual(["live-reply"]);
  });

  test("a live message does not stand in for a start older than the loaded messages", () => {
    const rows = [
      ...ROWS.slice(2),
      { ...userRow(6, "Anything else?"), id: "live-ask" },
    ];
    const task = taskView({ start_sequence: 0 });
    const placement = place({ rows, tasks: [task], hasMore: true });
    expect(placement.shown.has(task.id)).toBe(false);
  });

  test("a card knows the files the reply right above it already shows", () => {
    const FILE = "0b6c3d4e-1f2a-4b5c-8d9e-0f1a2b3c4d5e";
    const rows = [
      userRow(2, "Write the weekly report."),
      assistantRow(3, `It is in [report.md](workspace://${FILE}).`),
    ];
    const task = taskView({ start_sequence: 2 });
    const placement = place({ rows, tasks: [task] });
    expect(placement.after.get(`${SESSION}-seq-3`)?.[0].filesAbove).toEqual([
      FILE,
    ]);
  });

  test("a card under a reply that shows no file knows of none", () => {
    const task = taskView({ start_sequence: 2 });
    const placement = place({ tasks: [task] });
    expect(placement.after.get(`${SESSION}-seq-3`)?.[0].filesAbove).toEqual([]);
  });
});
