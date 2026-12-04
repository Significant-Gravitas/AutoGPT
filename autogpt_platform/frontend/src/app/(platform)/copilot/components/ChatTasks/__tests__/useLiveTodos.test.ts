import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import type { ChatRow } from "../rowFacts";
import { KEEPER_FOLLOW_MS } from "../useChatTasksQuery";
import { useLiveTodos } from "../useLiveTodos";
import { assistantRow, taskView, todoPart, userRow } from "./fixtures";

const TURN = {
  ...assistantRow(5, ""),
  parts: [
    todoPart([
      { content: "Find the quotes nobody answered", status: "completed" },
      { content: "Write a follow-up to each person", status: "completed" },
      { content: "Send the follow-ups you approve", status: "in_progress" },
    ]),
  ],
} as ChatRow;
const ASKED_AGAIN = userRow(6, "Also cc Dana on each one.");
const RECORD = taskView({ start_sequence: 2 });

interface Props {
  tasks: ReturnType<typeof taskView>[];
  chatRunning: boolean;
  lastMessage: ChatRow;
}

function doneCount(result: { current: ReturnType<typeof useLiveTodos> }) {
  return result.current?.todos.filter((todo) => todo.status === "completed")
    .length;
}

/** A turn that ticks two of three, ends, and a follow-up starts the next. */
function runIntoNextTurn() {
  const hook = renderHook((props: Props) => useLiveTodos(props), {
    initialProps: { tasks: [RECORD], chatRunning: true, lastMessage: TURN },
  });
  expect(doneCount(hook.result)).toBe(2);
  hook.rerender({ tasks: [RECORD], chatRunning: false, lastMessage: TURN });
  hook.rerender({
    tasks: [RECORD],
    chatRunning: true,
    lastMessage: ASKED_AGAIN,
  });
  expect(hook.result.current?.taskId).toBe(RECORD.id);
  expect(doneCount(hook.result)).toBe(2);
  return hook;
}

describe("useLiveTodos across the next turn", () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: false });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  test("lets go once the keeper has written the record", () => {
    const hook = runIntoNextTurn();
    const written = taskView({
      start_sequence: 2,
      updated_at: new Date("2026-12-04T09:30:00Z"),
    });
    hook.rerender({
      tasks: [written],
      chatRunning: true,
      lastMessage: ASKED_AGAIN,
    });
    expect(hook.result.current).toBeNull();
  });

  test("lets go when the keeper's time is up", () => {
    const hook = runIntoNextTurn();
    act(() => {
      vi.advanceTimersByTime(KEEPER_FOLLOW_MS - 1);
    });
    expect(doneCount(hook.result)).toBe(2);
    act(() => {
      vi.advanceTimersByTime(1);
    });
    expect(hook.result.current).toBeNull();
  });

  test("stay with their task when the next turn starts a newer one", () => {
    const hook = runIntoNextTurn();
    const newer = taskView({
      id: "task-2",
      title: "Book the venue",
      start_sequence: 6,
      created_at: new Date("2026-12-04T10:00:00Z"),
    });
    hook.rerender({
      tasks: [RECORD, newer],
      chatRunning: true,
      lastMessage: ASKED_AGAIN,
    });
    expect(hook.result.current?.taskId).toBe(RECORD.id);
    expect(doneCount(hook.result)).toBe(2);

    const venueTurn = {
      ...assistantRow(7, ""),
      parts: [todoPart([{ content: "Call the venue", status: "in_progress" }])],
    } as ChatRow;
    hook.rerender({
      tasks: [RECORD, newer],
      chatRunning: true,
      lastMessage: venueTurn,
    });
    expect(hook.result.current?.taskId).toBe("task-2");
    expect(hook.result.current?.todos.map((todo) => todo.content)).toEqual([
      "Call the venue",
    ]);
  });
});
