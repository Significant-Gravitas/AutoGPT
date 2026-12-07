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
    ["working", "Status: Working, stage 2 of 4", "Working"],
    ["needs_you", "Status: Your call, stage 3 of 4", "Your call"],
    ["done", "Status: Done, stage 4 of 4", "Done"],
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
    await userEvent.click(
      screen.getByRole("button", { name: "Ask Max to try again" }),
    );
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

  test("while a turn works on it, the card says the customer can leave", () => {
    renderCard({ status: "working", currentLine: "Checking each one" });
    expect(
      screen.getByText("You can leave. It'll be on Home when it's ready."),
    ).toBeDefined();
    expect(screen.getByText("Checking each one")).toBeDefined();
  });

  test("an email is promised only when one can reach the customer", () => {
    renderCard({ status: "working", emailOn: true });
    expect(
      screen.getByText("You can leave. You'll get an email when it's ready."),
    ).toBeDefined();
  });

  test("between turns a working task neither pulses nor says they can leave", () => {
    renderCard({
      status: "working",
      isLive: false,
      currentLine: "Checking each one",
      steps: [
        { name: "Check each one", state: "doing" },
        { name: "Send the list", state: "todo" },
      ],
      defaultStepsOpen: true,
    });
    expect(screen.queryByText(/^You can leave/)).toBeNull();
    const line = screen.getByTestId("expert-task-line");
    expect(line.querySelector(".motion-safe\\:animate-pulse")).toBeNull();
    expect(screen.queryByLabelText("in progress")).toBeNull();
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

describe("ExpertTaskCard steps when the status changes", () => {
  function card(props: Partial<ExpertTaskCardProps>) {
    return (
      <ExpertTaskCard
        title="Find 20 design agencies in Berlin"
        expert={MAX}
        status="working"
        steps={steps(3)}
        {...props}
      />
    );
  }

  function toggle(done: number) {
    return screen.getByRole("button", {
      name: `Max's to-do list: ${done} of 4 done`,
    });
  }

  test.each(["done", "stuck", "scheduled"] as const)(
    "a list open while it works closes when it turns %s, as a reloaded card shows it",
    (next) => {
      const { rerender } = render(card({}));
      expect(toggle(3).getAttribute("aria-expanded")).toBe("true");

      rerender(card({ status: next, steps: steps(4) }));
      expect(toggle(4).getAttribute("aria-expanded")).toBe("false");
    },
  );

  test("a list the person opened stays open when it finishes", async () => {
    const { rerender } = render(card({ defaultStepsOpen: false }));
    await userEvent.click(toggle(3));
    expect(toggle(3).getAttribute("aria-expanded")).toBe("true");

    rerender(
      card({ defaultStepsOpen: false, status: "done", steps: steps(4) }),
    );
    expect(toggle(4).getAttribute("aria-expanded")).toBe("true");
  });

  test("a turn waiting on the person keeps the list as it was", () => {
    const { rerender } = render(card({}));
    rerender(card({ status: "needs_you" }));
    expect(toggle(3).getAttribute("aria-expanded")).toBe("true");
  });

  test("a list open through an answer typed in the chat closes when the work ends", () => {
    const { rerender } = render(card({}));
    expect(toggle(3).getAttribute("aria-expanded")).toBe("true");

    rerender(card({ status: "needs_you" }));
    rerender(card({ status: "working" }));
    rerender(card({ status: "needs_you" }));
    expect(toggle(3).getAttribute("aria-expanded")).toBe("true");

    rerender(card({ status: "done", steps: steps(4) }));
    expect(toggle(4).getAttribute("aria-expanded")).toBe("false");
  });

  test("a list the person opened while it waited on them stays open when it finishes", async () => {
    const { rerender } = render(card({ defaultStepsOpen: false }));
    rerender(card({ defaultStepsOpen: false, status: "needs_you" }));
    await userEvent.click(toggle(3));
    expect(toggle(3).getAttribute("aria-expanded")).toBe("true");

    rerender(
      card({ defaultStepsOpen: false, status: "done", steps: steps(4) }),
    );
    expect(toggle(4).getAttribute("aria-expanded")).toBe("true");
  });

  test("a stopped task closes its list, even one the person opened", async () => {
    const { rerender } = render(card({ defaultStepsOpen: false }));
    await userEvent.click(toggle(3));

    rerender(card({ defaultStepsOpen: false, status: "cancelled" }));
    expect(toggle(3).getAttribute("aria-expanded")).toBe("false");
  });
});

describe("ExpertTaskCard design pass", () => {
  test("a scheduled repeat with no steps lists no to-do line", () => {
    renderCard({ status: "scheduled", steps: [], nextRun: "Dec 8, 9:00 AM" });
    expect(screen.queryByText("No to-do list yet.")).toBeNull();
  });

  test("a long name gives the list a short summary, so its chevron stays on the line", () => {
    renderCard({
      expert: { ...MAX, name: "Maximiliana Alexandrova-Featherstonehaugh" },
      steps: steps(1),
    });
    expect(screen.getByText(/^To-do list: \d+ of \d+ done$/)).toBeDefined();
  });

  test("a plain result shows its files and no line that only says Finished", () => {
    renderCard({
      status: "done",
      result: { summary: "", files: [{ id: "f1", name: "report.md" }] },
    });
    expect(screen.getByText("report.md")).toBeDefined();
    expect(screen.queryByText(/^Finished/)).toBeNull();
  });

  test("the answers are counted in the past form of what they did", () => {
    renderCard({
      status: "done",
      decided: { verb: "created", sent: 7, notSent: 2, failed: 1 },
    });
    expect(
      screen.getByText("7 created, 2 not created, 1 failed."),
    ).toBeDefined();
  });
});
