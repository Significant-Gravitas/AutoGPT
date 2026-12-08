import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, test, vi } from "vitest";
import { hiddenAsks, offersNextStep, pointerKind } from "../asks";
import { TaskAskPointer } from "../components/TaskAskPointer/TaskAskPointer";
import { closeSentence } from "../helpers";
import type { TaskPlacement } from "../placement";
import { taskView } from "./fixtures";

const NEXT_STEP = {
  ask: "Want me to write this report every week?",
  button: "Yes, every Monday at 9:00 AM",
  title: "Write this report every week",
  prompt: "Write it every week.",
  state: "offered",
} as const;

const offered = taskView({
  id: "task-report",
  status: "DONE",
  live_status: "DONE",
  title: "Write this week's report",
  result: { summary: "", files: [{ id: "file-1", name: "report.md" }] },
  next_step: NEXT_STEP,
});

const waiting = taskView({
  id: "task-approval",
  status: "NEEDS_YOU",
  live_status: "NEEDS_YOU",
  approvals: [{ review_id: "review-1", tool_call_id: "call-1", waiting: true }],
});

const stuck = taskView({
  id: "task-stuck",
  status: "STUCK",
  live_status: "STUCK",
});

const open = taskView({ id: "task-open" });

function pointerText(
  view: TaskView,
  { chatRunning = false, emailReachable = true } = {},
) {
  render(
    <TaskAskPointer
      view={view}
      chatRunning={chatRunning}
      emailReachable={emailReachable}
      onJump={vi.fn()}
    />,
  );
  return screen.getByTestId("task-ask-pointer").textContent ?? "";
}

function shown(...ids: string[]): TaskPlacement {
  return { after: new Map(), trailing: [], shown: new Set(ids) };
}

describe("a next step offered above the end of the chat", () => {
  test("counts as an ask until it is answered", () => {
    expect(offersNextStep(offered)).toBe(true);
    expect(
      offersNextStep({
        ...offered,
        next_step: { ...NEXT_STEP, state: "accepted" },
      }),
    ).toBe(false);
  });

  test("the end of the chat names the file, quotes the ask and points up to it", () => {
    const text = pointerText(offered);
    expect(text).toContain(
      "Max finished “Write this week's report”. report.md is ready.",
    );
    expect(text).toContain(
      "Max asks: Want me to write this report every week?",
    );
    expect(
      screen.getByRole("button", { name: "Go to the task" }),
    ).toBeDefined();
  });

  test("several result files are counted", () => {
    const text = pointerText({
      ...offered,
      result: {
        files: [
          { id: "file-1", name: "report.md" },
          { id: "file-2", name: "numbers.csv" },
        ],
      },
    });
    expect(text).toContain("“Write this week's report”. 2 files are ready.");
  });

  test("with no result file it says only what finished", () => {
    const text = pointerText({ ...offered, result: null });
    expect(text).toContain("Max finished “Write this week's report”.Max asks");
    expect(text).not.toContain("ready");
  });
});

describe("the end-of-chat pointer's words", () => {
  test("an approval asks for the person's OK on the quoted title", () => {
    expect(pointerText(waiting)).toContain(
      "Max needs your OK on “Follow up on 10 open quotes”.",
    );
  });

  test("a title ending in a question mark gets no full stop after it", () => {
    const text = pointerText({
      ...waiting,
      title: "Can you find 15 hotels in Berlin that buy framed art?",
    });
    expect(text).toContain(
      "needs your OK on “Can you find 15 hotels in Berlin that buy framed art?”",
    );
    expect(text).not.toContain("?.");
    expect(text).not.toContain("”.");
  });

  test("a title's own full stop goes after the quote, as on Home and in the email", () => {
    const text = pointerText({ ...offered, title: "Write the weekly report." });
    expect(text).toContain(
      "Max finished “Write the weekly report”. report.md is ready.",
    );
    expect(text).not.toContain(".”");
  });

  test("a trimmed title ending in … gets no full stop after it", () => {
    const text = pointerText({
      ...stuck,
      title: "Hey, could you go through my inbox and find every unpaid…",
    });
    expect(text).toContain(
      "Max is stuck on “Hey, could you go through my inbox and find every unpaid…”",
    );
    expect(text).not.toContain("….");
    expect(text).not.toContain("”.");
  });

  test("a stuck task says so", () => {
    expect(pointerText(stuck)).toContain(
      "Max is stuck on “Follow up on 10 open quotes”.",
    );
  });

  test("Otto's task names Otto", () => {
    expect(pointerText({ ...stuck, expert: null })).toContain(
      "Otto is stuck on “Follow up on 10 open quotes”.",
    );
  });

  test("a task worked on now says so, and that the person can leave, with the email", () => {
    const text = pointerText(open, { chatRunning: true });
    expect(text).toContain("Max is working on “Follow up on 10 open quotes”.");
    expect(
      screen.getByText("You can leave. You'll get an email when it's ready."),
    ).toBeDefined();
  });

  test("without an email that can reach them, the leave line points to Home", () => {
    pointerText(open, { chatRunning: true, emailReachable: false });
    expect(
      screen.getByText("You can leave. It'll be on Home when it's ready."),
    ).toBeDefined();
    expect(screen.queryByText(/email/)).toBeNull();
  });

  test("only a task worked on now has the leave line", () => {
    for (const view of [offered, waiting, stuck]) {
      const { unmount } = render(
        <TaskAskPointer
          view={view}
          chatRunning={false}
          emailReachable
          onJump={vi.fn()}
        />,
      );
      expect(screen.queryByText(/You can leave/)).toBeNull();
      unmount();
    }
  });
});

describe("closeSentence", () => {
  test.each([
    ["Write the report", "."],
    ["Write the report.", ""],
    ["Can you write the report?", ""],
    ["Write it now!", ""],
    ["Go through my inbox and find every unpaid…", ""],
  ])("after %j adds %j", (text, mark) => {
    expect(closeSentence(text)).toBe(mark);
  });
});

describe("tasks whose card is above the loaded messages", () => {
  test("each kind of pointer comes from the task's state", () => {
    expect(pointerKind(waiting, false)).toBe("approval");
    expect(pointerKind(offered, false)).toBe("offer");
    expect(pointerKind(stuck, false)).toBe("stuck");
    expect(pointerKind(open, true)).toBe("working");
  });

  test("a hidden task still pointed to: an offered next step, Stuck, or worked on now", () => {
    const tasks = [offered, stuck, open];
    expect(hiddenAsks(tasks, shown(), false).map((view) => view.id)).toEqual([
      "task-report",
      "task-stuck",
    ]);
    // While a turn runs an open task is worked on, as its card says.
    expect(hiddenAsks(tasks, shown(), true).map((view) => view.id)).toEqual([
      "task-report",
      "task-stuck",
      "task-open",
    ]);
    expect(pointerKind(stuck, true)).toBe("working");
  });

  test("a task on screen, finished and seen with nothing to answer, or cancelled gets none", () => {
    const tasks = [
      offered,
      taskView({
        id: "task-done",
        status: "DONE",
        live_status: "DONE",
        seen: true,
      }),
      taskView({
        id: "task-cancelled",
        status: "CANCELLED",
        live_status: "CANCELLED",
      }),
      {
        ...offered,
        id: "task-answered",
        seen: true,
        next_step: { ...NEXT_STEP, state: "declined" as const },
      },
    ];
    expect(hiddenAsks(tasks, shown("task-report"), true)).toEqual([]);
  });

  test("a hidden finished task whose result is not seen yet is pointed to as finished", () => {
    const unseen = taskView({
      id: "task-unseen",
      status: "DONE",
      live_status: "DONE",
      title: "Write this week's report",
      result: { summary: "", files: [{ id: "file-1", name: "report.md" }] },
    });
    expect(hiddenAsks([unseen], shown(), false)).toEqual([unseen]);
    expect(pointerKind(unseen, false)).toBe("finished");
    expect(pointerText(unseen)).toBe(
      "Max finished “Write this week's report”. report.md is ready.Go to the task",
    );
  });

  test("a hidden task waiting for an approval is left to the chat's queue", () => {
    expect(hiddenAsks([waiting], shown(), false)).toEqual([]);
    expect(hiddenAsks([waiting], shown(), true)).toEqual([]);
  });
});
