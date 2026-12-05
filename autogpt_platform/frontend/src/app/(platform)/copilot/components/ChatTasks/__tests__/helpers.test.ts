import { describe, expect, test } from "vitest";
import {
  cardStatus,
  currentLine,
  decisionOf,
  overlayLiveSteps,
  personOf,
  resultOf,
  taskChatHref,
} from "../helpers";
import { MAX, taskView } from "./fixtures";

describe("cardStatus", () => {
  test.each([
    ["WORKING", "WORKING", false, "working"],
    ["NEEDS_YOU", "NEEDS_YOU", false, "needs_you"],
    ["SCHEDULED", "SCHEDULED", false, "scheduled"],
    ["STUCK", "STUCK", false, "stuck"],
    ["DONE", "DONE", false, "done"],
    ["CANCELLED", "CANCELLED", false, "cancelled"],
    ["NEEDS_YOU", "WORKING", false, "working"],
    ["NEEDS_YOU", "NEEDS_YOU", true, "working"],
    ["DONE", "DONE", true, "done"],
    ["WORKING", "CANCELLED", false, "cancelled"],
  ] as const)(
    "%s (live %s, chat running %s) shows %s",
    (status, live, running, expected) => {
      const view = taskView({ status, live_status: live });
      expect(cardStatus(view, running)).toBe(expected);
    },
  );
});

describe("overlayLiveSteps", () => {
  const saved = [
    { name: "Find the quotes", state: "done" as const },
    { name: "Write the follow-ups", state: "doing" as const },
    { name: "Send them", state: "todo" as const },
  ];

  test("ticks move forward with the running turn", () => {
    const live = [
      { content: "Find the quotes", status: "completed" as const },
      { content: "Write the follow-ups", status: "completed" as const },
      { content: "Send them", status: "in_progress" as const },
    ];
    expect(overlayLiveSteps(saved, live).map((s) => s.state)).toEqual([
      "done",
      "done",
      "doing",
    ]);
  });

  test("a done step never goes back", () => {
    const live = [
      { content: "Find the quotes", status: "pending" as const },
      { content: "Write the follow-ups", status: "pending" as const },
      { content: "Send them", status: "pending" as const },
    ];
    expect(overlayLiveSteps(saved, live).map((s) => s.state)).toEqual([
      "done",
      "doing",
      "todo",
    ]);
  });

  test("a new list's names replace the saved ones, keeping matching ticks", () => {
    const live = [
      { content: "Find the quotes", status: "pending" as const },
      { content: "Check the replies", status: "in_progress" as const },
    ];
    expect(overlayLiveSteps(saved, live)).toEqual([
      { name: "Find the quotes", state: "done" },
      { name: "Check the replies", state: "doing" },
    ]);
  });

  test("no live list keeps the saved steps", () => {
    expect(overlayLiveSteps(saved, null)).toBe(saved);
  });
});

describe("card words", () => {
  test("the running step's words while working, else where it stands", () => {
    const view = taskView({ standing: "Writing", waiting_on: "Your approval" });
    const live = [
      {
        content: "Read the requests",
        status: "in_progress" as const,
        activeForm: "Reading the 8 requests",
      },
    ];
    expect(currentLine(view, "working", live)).toBe("Reading the 8 requests");
    expect(currentLine(view, "working", null)).toBe("Writing");
    expect(currentLine(view, "needs_you", null)).toBe("Your approval");
  });

  test("answers come to counts, and no counts is no decision", () => {
    expect(decisionOf({ sent: 8, not_sent: 2 })).toEqual({
      sent: 8,
      notSent: 2,
      failed: 0,
      unconfirmed: 0,
    });
    expect(decisionOf({ summary: "Done" })).toBeNull();
  });

  test("a result with files and no summary still reads as finished", () => {
    expect(resultOf({ files: [{ id: "f", name: "list.csv" }] })).toEqual({
      summary: "Finished",
      files: [{ id: "f", name: "list.csv" }],
    });
    expect(resultOf(null)).toBeNull();
  });

  test("an Expert without loaded details keeps a name that is not Otto's", () => {
    expect(personOf({ ...MAX, name: "" }, new Map())?.name).toBe(
      "Your teammate",
    );
    expect(personOf(MAX, new Map())?.role).toBe("Sales Development Rep");
    expect(personOf(null, new Map())).toBeNull();
  });

  test("the chat link opens at the task's card", () => {
    expect(taskChatHref(taskView())).toBe(
      "/copilot?sessionId=chat-max#task-task-1",
    );
  });
});
