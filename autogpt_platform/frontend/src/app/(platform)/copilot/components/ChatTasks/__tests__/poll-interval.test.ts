import { describe, expect, test } from "vitest";
import { tasksPollInterval } from "../useChatTasksQuery";
import { taskView } from "./fixtures";

// How often a chat reads its tasks again: while the keeper may still write,
// while a handed-out task's own chat runs a turn, now and then while one is
// open, and not at all otherwise.

const open = taskView({ id: "p-open", session_id: "other" });
const running = taskView({
  id: "p-running",
  session_id: "other",
  chat_running: true,
});
const done = taskView({
  id: "p-done",
  session_id: "other",
  status: "DONE",
  live_status: "DONE",
  chat_running: true,
});

describe("tasksPollInterval", () => {
  test("follows the keeper every 2 s after a turn here", () => {
    expect(tasksPollInterval([open], true)).toBe(2_000);
  });

  test("reads every 5 s while a handed-out task's chat runs a turn", () => {
    expect(tasksPollInterval([open, running], false)).toBe(5_000);
  });

  test("reads every 30 s while a handed-out task is open and idle", () => {
    expect(tasksPollInterval([open], false)).toBe(30_000);
  });

  test("stops with no open handed-out task", () => {
    expect(tasksPollInterval([done], false)).toBe(false);
    expect(tasksPollInterval(undefined, false)).toBe(false);
  });
});
