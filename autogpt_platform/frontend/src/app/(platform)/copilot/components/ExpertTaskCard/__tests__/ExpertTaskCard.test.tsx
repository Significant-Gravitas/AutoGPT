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

function statusMark() {
  return screen.getByTestId("expert-task-status");
}

// Hue only as a small mark: no tinted panel, no brand, no strong status
// text. The pulse classes and the success tick are allowed.
const TINTED =
  /(info|error|warning|success|accent)-surface|brand|accent-strong|text-(info|error|warning)-foreground/;

function tintedClasses(container: HTMLElement) {
  return [...container.querySelectorAll("*")]
    .map((element) => element.getAttribute("class") ?? "")
    .filter((classes) => TINTED.test(classes));
}

describe("ExpertTaskCard status", () => {
  test.each([
    ["working", "Working", "working", "Status: Working"],
    ["needs_you", "Needs you", "needs_you", "Status: Needs you"],
    ["scheduled", "Scheduled", "quiet", "Status: Scheduled"],
    ["stuck", "Stuck", "quiet", "Status: Stuck"],
    ["cancelled", "Stopped", "quiet", "Status: Cancelled"],
  ] as const)(
    "no stage track; %s is a dot and a grey word",
    (status, word, tone, spoken) => {
      renderCard({ status });
      expect(screen.queryByTestId("expert-task-track")).toBeNull();
      const mark = statusMark();
      expect(mark.textContent).toBe(word);
      expect(within(mark).getByTestId("task-status-dot").dataset.tone).toBe(
        tone,
      );
      expect(within(mark).getByText(word).className).toContain(
        "text-foreground-secondary",
      );
      expect(screen.getByText(spoken)).toBeDefined();
      expect(screen.queryByText(/stage \d of \d/)).toBeNull();
    },
  );

  test("no stage track; done is the success tick and a grey word", () => {
    renderCard({ status: "done", steps: steps(4) });
    expect(screen.queryByTestId("expert-task-track")).toBeNull();
    const mark = statusMark();
    expect(mark.textContent).toBe("Done");
    expect(within(mark).queryByTestId("task-status-dot")).toBeNull();
    expect(mark.querySelector("svg")?.getAttribute("class")).toContain(
      "text-success",
    );
    expect(screen.getByText("Status: Done")).toBeDefined();
  });

  test("the status mark ends the header, before the task's menu", () => {
    renderCard({ onStopTracking: vi.fn() });
    const mark = statusMark();
    const title = screen.getByRole("heading", {
      name: "Find 20 design agencies in Berlin",
    });
    const menu = screen.getByRole("button", { name: "More for this task" });
    expect(
      title.compareDocumentPosition(mark) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(
      mark.compareDocumentPosition(menu) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  test("a working card's dot pulses only while live", () => {
    const { rerender } = renderCard({ status: "working", isLive: true });
    const pulses = () =>
      within(statusMark())
        .getByTestId("task-status-dot")
        .classList.contains("motion-safe:animate-pulse");
    expect(pulses()).toBe(true);

    rerender(
      <ExpertTaskCard
        title="Find 20 design agencies in Berlin"
        expert={MAX}
        status="working"
        isLive={false}
        steps={steps(1)}
      />,
    );
    expect(pulses()).toBe(false);
  });

  test("Your call is never shown as passed", () => {
    renderCard({ status: "done", steps: steps(4) });
    expect(screen.queryByText("Your call")).toBeNull();
    expect(screen.queryByText("Asked")).toBeNull();
  });

  test("no card uses a tinted panel, brand or strong status text", () => {
    const cases: Partial<ExpertTaskCardProps>[] = [
      {
        status: "working",
        isLive: true,
        currentLine: "Checking each one",
        defaultStepsOpen: true,
      },
      {
        status: "working",
        isLive: false,
        currentLine: "Checking each one",
        defaultStepsOpen: true,
      },
      {
        status: "needs_you",
        currentLine: "Which list should I use?",
        decided: { verb: "sent", sent: 8, unconfirmed: 1 },
        defaultStepsOpen: true,
      },
      { status: "scheduled", steps: [], nextRun: "Dec 8, 9:00 AM" },
      {
        status: "stuck",
        stuckReason: "Gmail is not connected, so the drafts can't be saved.",
        onRetry: vi.fn(),
        defaultStepsOpen: true,
      },
      {
        status: "done",
        steps: steps(4),
        result: { lead: "Found 20.", files: [{ id: "f1", name: "a.md" }] },
        defaultStepsOpen: true,
      },
    ];
    for (const props of cases) {
      const { container, unmount } = renderCard(props);
      expect(tintedClasses(container), String(props.status)).toEqual([]);
      unmount();
    }
  });

  test("the live line's dot is the small status dot: working, or waiting on the person", () => {
    const { rerender } = renderCard({
      status: "working",
      currentLine: "Checking each one",
    });
    const dot = () =>
      within(screen.getByTestId("expert-task-line")).getByTestId(
        "task-status-dot",
      );
    expect(dot().classList.contains("size-1.5")).toBe(true);
    expect(dot().dataset.tone).toBe("working");

    rerender(
      <ExpertTaskCard
        title="Find 20 design agencies in Berlin"
        expert={MAX}
        status="needs_you"
        currentLine="I need your answer."
        steps={steps(1)}
      />,
    );
    expect(dot().classList.contains("size-1.5")).toBe(true);
    expect(dot().dataset.tone).toBe("needs_you");
  });

  test("a scheduled card's next run is a plain grey line", () => {
    renderCard({ status: "scheduled", steps: [], nextRun: "Dec 8, 9:00 AM" });
    const line = screen.getByText(
      "Next run Dec 8, 9:00 AM. Nothing to do until then.",
    );
    expect(line.className).toContain("text-foreground-secondary");
    expect(screen.getByTestId("expert-task-scheduled").className).not.toMatch(
      /bg-/,
    );
  });

  test("a stuck card's reason is in the error tone, with no panel behind it", () => {
    renderCard({
      status: "stuck",
      stuckReason: "Gmail is not connected, so the drafts can't be saved.",
      onRetry: vi.fn(),
    });
    const reason = screen.getByText(
      "Gmail is not connected, so the drafts can't be saved.",
    );
    expect(reason.classList.contains("text-error")).toBe(true);
    expect(screen.getByTestId("expert-task-stuck").className).not.toMatch(
      /bg-/,
    );
    expect(
      screen.getByRole("button", { name: "Ask Max to try again" }),
    ).toBeDefined();
  });

  test("an answer that can't be confirmed is grey text beside a warning dot", () => {
    renderCard({
      status: "done",
      steps: steps(4),
      decided: { verb: "sent", sent: 8, unconfirmed: 1 },
    });
    const check = screen.getByText("Can't confirm 1. Please check.");
    expect(check.className).toContain("text-foreground-secondary");
    const dot = within(screen.getByTestId("expert-task-decided")).getByTestId(
      "task-status-dot",
    );
    expect(dot.dataset.tone).toBe("needs_you");
  });

  test("the step in progress is the working dot, never brand", () => {
    renderCard({ status: "working", isLive: true, defaultStepsOpen: true });
    const doing = screen.getAllByTestId("expert-task-step")[1];
    const dot = within(doing).getByTestId("task-status-dot");
    expect(dot.dataset.tone).toBe("working");
    expect(dot.classList.contains("motion-safe:animate-pulse")).toBe(true);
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
      screen.getByText(
        "You can leave. It'll be on Home when I need you or when it's done.",
      ),
    ).toBeDefined();
    expect(screen.getByText("Checking each one")).toBeDefined();
  });

  test("the leave line is a plain grey line, with no box or icon", () => {
    renderCard({ status: "working", currentLine: "Checking each one" });
    const line = screen.getByText(
      "You can leave. It'll be on Home when I need you or when it's done.",
    );
    expect(line.className).toContain("text-foreground-secondary");
    expect(line.className).toContain("text-body-sm");
    const card = screen.getByTestId("expert-task-card");
    let box = line.parentElement;
    while (box && box !== card) {
      expect(box.className).not.toMatch(/bg-surface-muted|rounded-xl/);
      expect(box.querySelector("svg")).toBeNull();
      box = box.parentElement;
    }
  });

  test("the leave line closes the card, under the steps, as the mock draws it", () => {
    renderCard({
      status: "working",
      currentLine: "Checking each one",
      defaultStepsOpen: true,
    });
    const card = screen.getByTestId("expert-task-card");
    const line = screen.getByText(
      "You can leave. It'll be on Home when I need you or when it's done.",
    );
    const lastStep = screen.getByText("Save the list");
    expect(
      lastStep.compareDocumentPosition(line) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(card.lastElementChild?.contains(line)).toBe(true);
  });

  test("a stopped task's notice sits on the card with no box", () => {
    renderCard({
      status: "cancelled",
      cancelReason: "untracked",
      onTrack: vi.fn(),
    });
    const notice = screen.getByTestId("expert-task-cancelled");
    expect(notice.className).not.toMatch(/bg-surface|rounded/);
    expect(
      within(notice).getByText(
        "Max will answer here in the chat and nothing shows on Home.",
      ),
    ).toBeDefined();
  });

  test("the title is the card's h3 in the h5 heading look", () => {
    renderCard();
    const title = screen.getByRole("heading", {
      level: 3,
      name: "Find 20 design agencies in Berlin",
    });
    expect(title.className).toContain("font-poppins");
    expect(title.className).toContain("text-body-lg");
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

  test.each(["needs_you", "done", "stuck", "cancelled"] as const)(
    "a %s card with no steps has no to-do line",
    (status) => {
      renderCard({ status, steps: [] });
      expect(screen.queryByText("No to-do list yet.")).toBeNull();
    },
  );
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
      result: { lead: "", files: [{ id: "f1", name: "report.md" }] },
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

describe("ExpertTaskCard result", () => {
  const POINTS = [
    "Sales and refunds both match the ledger",
    "No total needed a fix",
    "The report is ready to share",
    "A fourth point the card leaves out",
  ];

  test("the result leads with result_lead and up to three points", () => {
    renderCard({
      status: "done",
      steps: steps(4),
      result: {
        lead: "Every total in this week's numbers adds up.",
        points: POINTS,
        files: [{ id: "f1", name: "report.md" }],
      },
      onOpenFile: vi.fn(),
    });

    const result = screen.getByTestId("expert-task-result");
    expect(within(result).queryByText("Result")).toBeNull();
    expect(
      within(result).getByTestId("expert-task-result-lead").textContent,
    ).toBe("Every total in this week's numbers adds up.");
    const found = within(result).getByRole("list", { name: "What I found" });
    expect(
      within(found)
        .getAllByRole("listitem")
        .map((item) => item.textContent),
    ).toEqual(POINTS.slice(0, 3));
    const [file] = within(
      within(result).getByRole("list", { name: "Files" }),
    ).getAllByRole("listitem");
    expect(file.classList.contains("bg-surface-muted")).toBe(true);
    expect(file.className).not.toMatch(/(^|\s)border(\s|-)/);
    const open = within(file).getByRole("button", { name: "Open report.md" });
    expect(open.classList.contains("bg-surface")).toBe(true);
    expect(open.classList.contains("bg-action")).toBe(false);
    expect(within(result).queryByText("Saved to Files")).toBeNull();
  });

  test("a done card leads with the result, then what the answers came to, then the points", () => {
    renderCard({
      status: "done",
      steps: steps(4),
      decided: { verb: "created", sent: 3, notSent: 2 },
      result: {
        lead: "I finished “Create five folders”.",
        points: ["Client notes is the first one"],
        files: [],
      },
    });

    const text = screen.getByTestId("expert-task-card").textContent ?? "";
    const order = [
      "I finished “Create five folders”.",
      "3 created, 2 not created.",
      "Client notes is the first one",
    ].map((part) => text.indexOf(part));
    expect(order.every((at) => at >= 0)).toBe(true);
    expect(order).toEqual([...order].sort((a, b) => a - b));
  });

  test("no points, no list", () => {
    renderCard({
      status: "done",
      steps: steps(4),
      result: { lead: "Every total adds up.", points: [], files: [] },
    });

    expect(screen.getByText("Every total adds up.")).toBeDefined();
    expect(screen.queryByRole("list", { name: "What I found" })).toBeNull();
    expect(screen.queryByRole("list", { name: "Files" })).toBeNull();
  });
});
