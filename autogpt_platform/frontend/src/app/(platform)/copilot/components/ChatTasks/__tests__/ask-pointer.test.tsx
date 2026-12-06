import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, test, vi } from "vitest";
import { offersNextStep } from "../asks";
import { TaskAskPointer } from "../components/TaskAskPointer/TaskAskPointer";
import { taskView } from "./fixtures";

const offered = taskView({
  status: "DONE",
  live_status: "DONE",
  title: "Write this week's report",
  next_step: {
    ask: "Want me to write this report every week?",
    button: "Yes, every Monday at 9:00 AM",
    title: "Write this report every week",
    prompt: "Write it every week.",
    state: "offered",
  },
});

describe("a next step offered above the end of the chat", () => {
  test("counts as an ask until it is answered", () => {
    expect(offersNextStep(offered)).toBe(true);
    expect(
      offersNextStep({
        ...offered,
        next_step: { ...offered.next_step!, state: "accepted" },
      }),
    ).toBe(false);
  });

  test("the end of the chat points up to it", () => {
    render(<TaskAskPointer view={offered} onJump={vi.fn()} />);
    expect(screen.getByTestId("task-ask-pointer").textContent).toContain(
      "offers a next step for Write this week's report.",
    );
    expect(
      screen.getByRole("button", { name: "Go to the task" }),
    ).toBeDefined();
  });
});
