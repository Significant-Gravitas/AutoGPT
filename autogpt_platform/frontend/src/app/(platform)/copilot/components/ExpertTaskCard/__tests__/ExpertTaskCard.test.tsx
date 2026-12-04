import { render, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { ExpertTaskCard, type ExpertTaskCardProps } from "../ExpertTaskCard";
import type { ExpertTaskPerson, ExpertTaskStep } from "../helpers";

vi.mock(
  "framer-motion",
  async () => (await import("./framerMotionMock")).framerMotionMock,
);

const MAX: ExpertTaskPerson = {
  id: "max",
  name: "Max",
  role: "Sales Development Rep",
  avatarUrl: null,
};

function steps(done: number): ExpertTaskStep[] {
  return ["Search", "Check", "Find a contact", "Save the list"].map(
    (name, index) => ({
      name,
      state: index < done ? "done" : index === done ? "doing" : "todo",
    }),
  );
}

function renderCard(props: Partial<ExpertTaskCardProps> = {}) {
  return render(
    <ExpertTaskCard
      title="Find 20 design agencies in Berlin"
      expert={MAX}
      status="working"
      steps={steps(1)}
      {...props}
    />,
  );
}

function currentStage() {
  const track = screen.getByTestId("expert-task-track");
  return within(track)
    .getAllByText(/^(Asked|Working|Your call|Done)$/)
    .find((label) => label.parentElement?.dataset.state === "current")
    ?.textContent;
}

describe("ExpertTaskCard status", () => {
  test.each([
    ["asked", "Status: Asked, step 1 of 4", "Asked"],
    ["working", "Status: Working, step 2 of 4", "Working"],
    ["needs_you", "Status: Your call, step 3 of 4", "Your call"],
    ["done", "Status: Done, step 4 of 4", "Done"],
  ] as const)("%s fills the track up to its stage", (status, spoken, stage) => {
    renderCard({ status });
    expect(screen.getByText(spoken)).toBeDefined();
    expect(currentStage()).toBe(stage);
  });

  test("stuck says so with the reason and a way to try again", async () => {
    const onRetry = vi.fn();
    renderCard({
      status: "stuck",
      stuckReason: "I couldn't open QuickBooks because it isn't connected.",
      onRetry,
    });
    expect(screen.getByText("Status: Stuck")).toBeDefined();
    expect(screen.queryByTestId("expert-task-track")).toBeNull();
    expect(
      screen.getByText(
        "I couldn't open QuickBooks because it isn't connected.",
      ),
    ).toBeDefined();
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  test.each([
    ["untracked", "Status: Stopped tracking"],
    ["cancelled", "Status: Cancelled"],
  ] as const)("cancelled (%s) has its own state", (cancelReason, spoken) => {
    renderCard({ status: "cancelled", cancelReason });
    expect(screen.getByText(spoken)).toBeDefined();
    expect(screen.queryByTestId("expert-task-track")).toBeNull();
    expect(
      screen.queryByRole("button", { name: "More for this task" }),
    ).toBeNull();
  });

  test("while working, the Expert says the customer can leave", () => {
    renderCard({ status: "working", currentLine: "Checking each one" });
    expect(
      screen.getByText("You can leave. I'll email you when it's ready."),
    ).toBeDefined();
    expect(screen.getByText("Checking each one")).toBeDefined();
  });

  test("the card is named by its title and shows who has it", () => {
    renderCard();
    expect(
      screen.getByRole("article", {
        name: "Find 20 design agencies in Berlin",
      }),
    ).toBeDefined();
    expect(screen.getByText("Max, Sales Development Rep")).toBeDefined();
  });
});

describe("ExpertTaskCard steps", () => {
  test("the to-do list opens and closes", async () => {
    renderCard({ status: "done", steps: steps(4) });
    const toggle = screen.getByRole("button", {
      name: "Max's to-do list: 4 of 4 done",
    });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText("Save the list")).toBeNull();

    await userEvent.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getAllByTestId("expert-task-step")).toHaveLength(4);
    expect(screen.getByText("Save the list")).toBeDefined();

    await userEvent.click(toggle);
    expect(screen.queryByText("Save the list")).toBeNull();
  });

  test("each step says its state to a screen reader and ticks live", () => {
    const { rerender } = renderCard({ status: "working", steps: steps(1) });
    const items = screen.getAllByTestId("expert-task-step");
    expect(items.map((item) => item.textContent)).toEqual([
      "Done: Search",
      "In progress: Check",
      "To do: Find a contact",
      "To do: Save the list",
    ]);

    rerender(
      <ExpertTaskCard
        title="Find 20 design agencies in Berlin"
        expert={MAX}
        status="working"
        steps={steps(2)}
      />,
    );
    expect(
      screen.getByRole("button", { name: "Max's to-do list: 2 of 4 done" }),
    ).toBeDefined();
    expect(screen.getAllByTestId("expert-task-step")[1].textContent).toBe(
      "Done: Check",
    );
  });

  test("a failed step says so", () => {
    renderCard({
      status: "stuck",
      defaultStepsOpen: true,
      steps: [
        { name: "List what is needed", state: "done" },
        { name: "Open QuickBooks", state: "failed" },
      ],
    });
    expect(screen.getAllByTestId("expert-task-step")[1].textContent).toBe(
      "Failed: Open QuickBooks",
    );
  });

  test("a 300-step list shows a window, then all of it", async () => {
    const long: ExpertTaskStep[] = Array.from({ length: 300 }, (_, i) => ({
      name: `Step ${i + 1}`,
      state: i < 150 ? "done" : i === 150 ? "doing" : "todo",
    }));
    renderCard({ steps: long, defaultStepsOpen: true });
    expect(screen.getAllByTestId("expert-task-step")).toHaveLength(8);
    expect(screen.getByText("Step 151")).toBeDefined();
    expect(screen.getByText("148 earlier steps")).toBeDefined();

    await userEvent.click(
      screen.getByRole("button", { name: "Show all 300 steps" }),
    );
    expect(screen.getAllByTestId("expert-task-step")).toHaveLength(300);
  });

  test("with no steps yet it says so", () => {
    renderCard({ steps: [] });
    expect(screen.getByText("No to-do list yet.")).toBeDefined();
  });
});
