import { describe, expect, test } from "vitest";
import { chipFacts } from "../chipFacts";
import { taskView } from "./fixtures";

// Every step ticked; the keeper has not written Done yet, and the task list
// as last read still says the chat runs.
const ALL_TICKED = taskView({
  chat_running: true,
  steps: [
    { name: "Find the quotes nobody answered", state: "done" },
    { name: "Send the follow-ups you approve", state: "done" },
  ],
  steps_done: 2,
  steps_total: 2,
});

describe("the chip's dot", () => {
  test("moves only while a reply runs, as the card's does", () => {
    const facts = { tasks: [ALL_TICKED], live: null, chatRunning: true };
    expect(chipFacts({ ...facts, replyRunning: true })?.live).toBe(true);
    expect(chipFacts({ ...facts, replyRunning: false })?.live).toBe(false);
  });
});
