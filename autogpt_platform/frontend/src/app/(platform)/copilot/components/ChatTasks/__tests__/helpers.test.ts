import { describe, expect, test } from "vitest";
import {
  cardStatus,
  currentLine,
  decisionOf,
  overlayLiveSteps,
  personOf,
  recordSteps,
  resultOf,
  taskChatHref,
} from "../helpers";
import { stuckReasonOf } from "../cardFacts";
import { chipFacts } from "../chipFacts";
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

describe("a sign-in asked during the reply", () => {
  // The record stays Working while the reply runs; the server reads the ask
  // as needing the person at once.
  const asked = taskView({
    status: "WORKING",
    live_status: "NEEDS_YOU",
    waiting_on: "You to connect GitHub",
  });

  test.each([true, false])(
    "needs the person at once (chat running %s)",
    (running) => {
      expect(cardStatus(asked, running)).toBe("needs_you");
    },
  );

  test("names the app on the card and on the pointer", () => {
    const status = cardStatus(asked, true);
    expect(currentLine(asked, status, null)).toBe(
      "I need you to connect GitHub.",
    );
    expect(currentLine(asked, status, null, "fact")).toBe(
      "Waiting on you to connect GitHub",
    );
  });

  test("works once the reply ticks every step, before the next read", () => {
    // The server stops asking beside a full set of ticked steps: the work
    // went on without the sign-in. The card follows the stream's ticks
    // until the tasks are read again.
    const ticked = overlayLiveSteps(recordSteps(asked.steps), [
      { content: "Find the quotes nobody answered", status: "completed" },
      { content: "Write a follow-up to each person", status: "completed" },
      { content: "Send the follow-ups you approve", status: "completed" },
    ]);
    expect(cardStatus(asked, true, ticked)).toBe("working");
    expect(cardStatus(asked, true, recordSteps(asked.steps))).toBe("needs_you");
  });

  test("the chip agrees with the card once every step is ticked", () => {
    const todos = (asked.steps ?? []).map((step) => ({
      content: step.name,
      status: "completed" as const,
    }));
    const chip = chipFacts({
      tasks: [asked],
      live: { taskId: asked.id, todos },
      chatRunning: true,
      replyRunning: true,
    });
    expect(chip?.label).not.toContain("needs you");
    expect(chip?.tone).toBe("working");
  });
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
    // Said by the Expert whose face the card shows.
    expect(currentLine(view, "needs_you", null)).toBe("I need your approval.");
  });

  test("a card that reads Working only because the chat runs a reply never says it waits", () => {
    // The record still needs the person (read before they answered); the
    // reply to their answer is running, so nothing waits on them now.
    const waiting = {
      status: "NEEDS_YOU",
      live_status: "NEEDS_YOU",
      waiting_on: "Your answer",
      standing: "Waiting on your answer",
    } as const;
    expect(
      currentLine(taskView({ ...waiting, steps: [] }), "working", null),
    ).toBeNull();
    expect(
      currentLine(
        taskView({
          ...waiting,
          steps: [
            { name: "Find the new posts", state: "done" },
            { name: "Draft the digest", state: "doing" },
          ],
        }),
        "working",
        null,
      ),
    ).toBe("Draft the digest");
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

  test("a view without a lead leaves a plain result line to the file rows", () => {
    expect(
      resultOf({
        result: {
          summary: "Finished: list.csv",
          files: [{ id: "f", name: "list.csv" }],
        },
        plain_result: true,
      }),
    ).toEqual({ lead: "", points: [], files: [{ id: "f", name: "list.csv" }] });
    expect(
      resultOf({ result: { summary: "Finished" }, plain_result: true }),
    ).toBeNull();
  });

  test("a result with files and no summary shows its files", () => {
    expect(
      resultOf({ result: { files: [{ id: "f", name: "list.csv" }] } }),
    ).toEqual({ lead: "", points: [], files: [{ id: "f", name: "list.csv" }] });
    expect(resultOf({ result: null })).toBeNull();
  });

  test("the result leads with the server's lead, with up to three points", () => {
    expect(
      resultOf({
        result: {
          summary: "Finished",
          points: [" One ", "", "Two", "Three", "Four"],
        },
        plain_result: true,
        result_lead: "I finished “Weekly report”.",
      }),
    ).toEqual({
      lead: "I finished “Weekly report”.",
      points: ["One", "Two", "Three"],
      files: [],
    });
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
      "/home?sessionId=chat-max#task-task-1",
    );
  });
});

describe("what went wrong, for a stuck task", () => {
  test("names the action that failed, else the step it stopped at, never the title", () => {
    const failed = taskView({
      status: "STUCK",
      title: "Make the ten folders",
      approvals: [
        {
          review_id: "r1",
          tool_call_id: "c1",
          headline: "Create library folder “Client 5”",
          state: "failed",
          waiting: false,
        },
      ],
    });
    const stopped = taskView({
      status: "STUCK",
      title: "Check the suppliers",
      standing: "Check the suppliers",
      steps: [{ name: "Check supplier 181", state: "failed" }],
    });

    expect(stuckReasonOf(failed)).toBe(
      "Create library folder “Client 5” didn't work.",
    );
    expect(stuckReasonOf(stopped)).toBe("Stuck at: Check supplier 181");
  });
});
