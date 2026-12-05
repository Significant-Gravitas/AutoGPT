import { describe, expect, test } from "vitest";
import { quoteUpdates } from "../quotes";
import {
  SESSION,
  assistantRow,
  backgroundRow,
  resultRow,
  taskView,
  userRow,
  wakeRow,
} from "./fixtures";

const ASK = "Can you follow up on the quotes nobody answered?";

describe("quoteUpdates", () => {
  test("an update after the person moved on quotes where the task started", () => {
    const rows = [
      userRow(2, ASK),
      assistantRow(3, "I need one thing from you to keep going."),
      userRow(4, "Different topic: how fast should I answer?"),
      assistantRow(5, "One working day."),
      wakeRow(6),
      resultRow(7, "review-1"),
      assistantRow(8, "All 10 are sent."),
    ];
    const task = taskView({
      start_sequence: 2,
      approvals: [
        { review_id: "review-1", tool_call_id: "call-1", waiting: false },
      ],
    });
    const quotes = quoteUpdates({ rows, sessionId: SESSION, tasks: [task] });
    expect([...quotes.keys()]).toEqual([`${SESSION}-seq-8`]);
    expect(quotes.get(`${SESSION}-seq-8`)).toEqual({
      task,
      startRowId: `${SESSION}-seq-2`,
      startText: ASK,
    });
  });

  test("an update right after the task's own turn needs no quote", () => {
    const rows = [
      userRow(2, ASK),
      assistantRow(3, "I need one thing from you."),
      wakeRow(4),
      assistantRow(5, "All 10 are sent."),
    ];
    const quotes = quoteUpdates({
      rows,
      sessionId: SESSION,
      tasks: [taskView({ start_sequence: 2 })],
    });
    expect(quotes.size).toBe(0);
  });

  test("a reply to something the person typed is never an update", () => {
    const rows = [
      userRow(2, ASK),
      assistantRow(3, "On it."),
      userRow(4, "Also, thanks."),
      assistantRow(5, "Any time."),
    ];
    const quotes = quoteUpdates({
      rows,
      sessionId: SESSION,
      tasks: [taskView({ start_sequence: 2 })],
    });
    expect(quotes.size).toBe(0);
  });

  test("a background result after the person moved on is an update", () => {
    const rows = [
      userRow(2, ASK),
      assistantRow(3, "On it."),
      userRow(4, "Unrelated question."),
      assistantRow(5, "Answer."),
      assistantRow(6, "The research finished.", {
        background_task_stage: "followup",
      }),
    ];
    const quotes = quoteUpdates({
      rows,
      sessionId: SESSION,
      tasks: [taskView({ start_sequence: 2 })],
    });
    expect(quotes.get(`${SESSION}-seq-6`)?.startRowId).toBe(`${SESSION}-seq-2`);
  });

  test("a start that is not loaded quotes the words the list keeps and still jumps by sequence", () => {
    const rows = [
      userRow(40, "Unrelated question."),
      assistantRow(41, "Answer."),
      wakeRow(42),
      assistantRow(43, "All 10 are sent."),
    ];
    const task = taskView({ start_sequence: 2, start_text: ASK });
    const quote = quoteUpdates({ rows, sessionId: SESSION, tasks: [task] }).get(
      `${SESSION}-seq-43`,
    );
    expect(quote).toEqual({ task, startRowId: null, startText: ASK });
  });

  test("a start that is not loaded and kept no words quotes the title", () => {
    const rows = [
      userRow(40, "Unrelated question."),
      assistantRow(41, "Answer."),
      wakeRow(42),
      assistantRow(43, "All 10 are sent."),
    ];
    const task = taskView({ start_sequence: 2, start_text: null });
    const quote = quoteUpdates({ rows, sessionId: SESSION, tasks: [task] }).get(
      `${SESSION}-seq-43`,
    );
    expect(quote).toEqual({ task, startRowId: null, startText: null });
  });

  test("the update quotes the task whose approval was answered", () => {
    const rows = [
      userRow(2, ASK),
      assistantRow(3, "Drafted."),
      userRow(4, "Also find agencies in Berlin."),
      assistantRow(5, "Searching."),
      userRow(6, "Thanks."),
      assistantRow(7, "Sure."),
      wakeRow(8),
      resultRow(9, "review-quotes"),
      assistantRow(10, "All 10 are sent."),
    ];
    const quotes = taskView({
      id: "quotes",
      start_sequence: 2,
      created_at: new Date("2026-12-04T09:00:00Z"),
      approvals: [
        { review_id: "review-quotes", tool_call_id: "c", waiting: false },
      ],
    });
    const berlin = taskView({
      id: "berlin",
      title: "Find 20 design agencies in Berlin",
      start_sequence: 4,
      created_at: new Date("2026-12-04T09:30:00Z"),
    });
    const quote = quoteUpdates({
      rows,
      sessionId: SESSION,
      tasks: [quotes, berlin],
    }).get(`${SESSION}-seq-10`);
    expect(quote?.task.id).toBe("quotes");
  });

  test("a stopped task's chat is a plain chat again", () => {
    const rows = [
      userRow(2, ASK),
      assistantRow(3, "On it."),
      userRow(4, "Unrelated."),
      assistantRow(5, "Answer."),
      wakeRow(6),
      assistantRow(7, "Sent."),
    ];
    const quotes = quoteUpdates({
      rows,
      sessionId: SESSION,
      tasks: [taskView({ start_sequence: 2, status: "CANCELLED" })],
    });
    expect(quotes.size).toBe(0);
  });

  describe("a finished task", () => {
    const FINISHED = new Date("2026-12-04T09:30:00Z");
    const done = taskView({
      status: "DONE",
      live_status: "DONE",
      start_sequence: 2,
      finished_at: FINISHED,
    });
    const rows = [
      userRow(2, ASK),
      assistantRow(3, "All 10 are sent."),
      userRow(4, "Separately, can you research three CRMs?"),
      assistantRow(5, "Started that research in the background."),
      backgroundRow(6, "Here is the CRM comparison you asked for."),
    ];

    test("is not quoted by a later reply about something else", () => {
      const turnStats = new Map([
        [`${SESSION}-seq-6`, { createdAt: "2026-12-04T11:00:00Z" }],
      ]);
      const quotes = quoteUpdates({
        rows,
        sessionId: SESSION,
        tasks: [done],
        turnStats,
      });
      expect(quotes.size).toBe(0);
    });

    test("is quoted by the update that finished it", () => {
      const turnStats = new Map([
        [`${SESSION}-seq-6`, { createdAt: "2026-12-04T09:29:00Z" }],
      ]);
      const quotes = quoteUpdates({
        rows,
        sessionId: SESSION,
        tasks: [done],
        turnStats,
      });
      expect(quotes.get(`${SESSION}-seq-6`)?.task).toBe(done);
    });
  });
});
