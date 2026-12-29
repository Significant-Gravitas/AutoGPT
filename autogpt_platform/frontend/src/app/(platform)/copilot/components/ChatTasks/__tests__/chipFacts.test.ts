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

describe("the chip's words", () => {
  // On a phone the line is cut from its end, so what the task needs or how
  // far it got comes first, whole, and only the title is ever cut short.
  const facts = { live: null, chatRunning: false, replyRunning: false };

  test("a task that needs the person leads with it, then its title", () => {
    const asked = taskView({
      title: "Build a list of 25 companies that look like your best ones.",
      status: "NEEDS_YOU",
      live_status: "NEEDS_YOU",
      waiting_on: "Your answer",
    });
    const chip = chipFacts({ ...facts, tasks: [asked] });
    expect(chip?.lead).toBe("Needs you");
    expect(chip?.title).toBe(
      "Build a list of 25 companies that look like your best ones",
    );
    expect(chip?.label).toBe(
      "Needs you: Build a list of 25 companies that look like your best ones",
    );
  });

  test("a task at work leads with its count", () => {
    const working = taskView({
      title: "Plan my week",
      steps: [
        { name: "Read the calendar", state: "done" },
        { name: "Find the gaps", state: "doing" },
        { name: "Book the focus time", state: "todo" },
      ],
      steps_done: 1,
      steps_total: 3,
    });
    const chip = chipFacts({ ...facts, tasks: [working] });
    expect(chip?.lead).toBe("1 of 3 done");
    expect(chip?.label).toBe("1 of 3 done: Plan my week");
  });

  test("a task with no steps says only its title", () => {
    const chip = chipFacts({
      ...facts,
      tasks: [taskView({ title: "Plan my week", steps: [] })],
    });
    expect(chip?.lead).toBeNull();
    expect(chip?.label).toBe("Plan my week");
  });
});
