import { describe, expect, test } from "vitest";
import { tasksPollInterval } from "../useChatTasksQuery";
import { taskView } from "./fixtures";

// How often a chat reads its tasks again: while the keeper may still write,
// while a reply runs in a chat with no open task yet (its task can start
// during the reply), while a handed-out task's own chat runs a turn, now and
// then while one is open, and not at all otherwise.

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

const ownOpen = taskView({ id: "own-open" });
const ownDone = taskView({
  id: "own-done",
  status: "DONE",
  live_status: "DONE",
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

  test("reads every 3 s while a reply runs in a chat with no open task", () => {
    expect(tasksPollInterval([], false, { running: true, tasks: [] })).toBe(
      3_000,
    );
    expect(
      tasksPollInterval(undefined, false, { running: true, tasks: [ownDone] }),
    ).toBe(3_000);
    expect(
      tasksPollInterval([open], false, { running: true, tasks: undefined }),
    ).toBe(3_000);
  });

  test("reads every 3 s while the running reply shows a sign-in", () => {
    // The stream says nothing of what the task waits on: the card turns to
    // Needs you only once the chat reads its tasks again.
    expect(
      tasksPollInterval([], false, {
        running: true,
        tasks: [ownOpen],
        signInShown: true,
      }),
    ).toBe(3_000);
  });

  test("leaves a running chat's open task to the stream", () => {
    expect(
      tasksPollInterval([], false, { running: true, tasks: [ownOpen] }),
    ).toBe(false);
  });

  test("stops while the chat is idle with no open task", () => {
    expect(tasksPollInterval([], false, { running: false, tasks: [] })).toBe(
      false,
    );
    expect(
      tasksPollInterval([done], false, { running: false, tasks: [ownDone] }),
    ).toBe(false);
  });

  test("stops with no open handed-out task", () => {
    expect(tasksPollInterval([done], false)).toBe(false);
    expect(tasksPollInterval(undefined, false)).toBe(false);
  });
});
