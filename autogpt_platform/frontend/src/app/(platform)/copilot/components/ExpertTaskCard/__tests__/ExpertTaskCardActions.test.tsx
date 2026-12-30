import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { ExpertTaskCard, type ExpertTaskCardProps } from "../ExpertTaskCard";
import { ExpertTaskCardError } from "../components/ExpertTaskCardError/ExpertTaskCardError";
import { ExpertTaskCardSkeleton } from "../components/ExpertTaskCardSkeleton/ExpertTaskCardSkeleton";
import type { ExpertTaskPerson } from "../helpers";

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
const REMY: ExpertTaskPerson = {
  id: "remy",
  name: "Remy",
  role: "Email Marketing Manager",
  avatarUrl: null,
};

function renderCard(props: Partial<ExpertTaskCardProps> = {}) {
  return render(
    <ExpertTaskCard
      title="Follow up on 10 open quotes"
      expert={MAX}
      status="working"
      steps={[{ name: "Find the quotes", state: "done" }]}
      {...props}
    />,
  );
}

describe("ExpertTaskCard when it needs the customer", () => {
  test("the ask goes in its slot", () => {
    renderCard({
      status: "needs_you",
      ask: <button type="button">Send all 10</button>,
    });
    expect(screen.getByRole("button", { name: "Send all 10" })).toBeDefined();
    expect(screen.queryByText(/^You can leave/)).toBeNull();
  });

  test.each([
    [
      { summary: "10 emails sent. Max will tell you who replies." },
      "10 emails sent. Max will tell you who replies.",
    ],
    [{ sent: 8, notSent: 2 }, "8 sent, 2 not sent."],
    [{ sent: 9, failed: 1 }, "9 sent, 1 failed."],
    [{ unconfirmed: 1 }, "Can't confirm 1. Please check."],
  ])("after the answer it says what was decided", (decided, line) => {
    renderCard({ decided });
    expect(screen.getByRole("region", { name: "Decided" })).toBeDefined();
    expect(screen.getByText(line)).toBeDefined();
  });
});

describe("ExpertTaskCard when done", () => {
  const result = {
    lead: "20 design agencies in Berlin, each with a named contact.",
    files: [{ id: "file-1", name: "berlin-agencies.csv" }],
  };

  test("shows the result and opens its file", async () => {
    const onOpenFile = vi.fn();
    renderCard({ status: "done", result, onOpenFile });
    expect(screen.getByText(result.lead)).toBeDefined();
    await userEvent.click(
      screen.getByRole("button", { name: "Open berlin-agencies.csv" }),
    );
    expect(onOpenFile).toHaveBeenCalledWith("file-1");
  });

  test("the next step button says what happens and calls back", async () => {
    const onAcceptNextStep = vi.fn();
    const onDeclineNextStep = vi.fn();
    renderCard({
      status: "done",
      result,
      nextStep: {
        ask: "Want me to write a first email?",
        button: "Yes, write it",
      },
      onAcceptNextStep,
      onDeclineNextStep,
    });
    expect(screen.getByText("Want me to write a first email?")).toBeDefined();
    await userEvent.click(
      screen.getByRole("button", { name: "Yes, write it" }),
    );
    expect(onAcceptNextStep).toHaveBeenCalledTimes(1);
    await userEvent.click(screen.getByRole("button", { name: "Not now" }));
    expect(onDeclineNextStep).toHaveBeenCalledTimes(1);
  });

  test("the next step is never a primary button: a secondary yes and a quiet Not now", () => {
    renderCard({
      status: "done",
      result,
      nextStep: {
        ask: "Want me to write a first email?",
        button: "Yes, write it",
      },
      onAcceptNextStep: vi.fn(),
      onDeclineNextStep: vi.fn(),
    });

    const yes = screen.getByRole("button", { name: "Yes, write it" });
    expect(yes.classList.contains("bg-action")).toBe(false);
    expect(yes.classList.contains("bg-surface")).toBe(true);
    const notNow = screen.getByRole("button", { name: "Not now" });
    expect(notNow.classList.contains("bg-surface")).toBe(false);
  });

  test("an answered next step is not offered again", () => {
    renderCard({
      status: "done",
      result,
      nextStep: { ask: "Want me to?", button: "Yes", state: "declined" },
    });
    expect(screen.queryByRole("group", { name: "Want me to?" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Not now" })).toBeNull();
  });
});

describe("ExpertTaskCard menu", () => {
  test("stop tracking calls back", async () => {
    const onStopTracking = vi.fn();
    renderCard({ onStopTracking });
    await userEvent.click(
      screen.getByRole("button", { name: "More for this task" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Stop tracking" }),
    );
    expect(onStopTracking).toHaveBeenCalledTimes(1);
  });

  test("give it to someone else lists the team and calls back", async () => {
    const onReassign = vi.fn();
    renderCard({ teammates: [REMY], onReassign });
    await userEvent.click(
      screen.getByRole("button", { name: "More for this task" }),
    );
    expect(await screen.findByText("Give it to")).toBeDefined();
    await userEvent.click(
      await screen.findByRole("menuitem", {
        name: "Give it to Remy, Email Marketing Manager",
      }),
    );
    expect(onReassign).toHaveBeenCalledWith("remy");
  });

  test("a finished task has no menu", () => {
    renderCard({ status: "done", onStopTracking: vi.fn() });
    expect(
      screen.queryByRole("button", { name: "More for this task" }),
    ).toBeNull();
  });
});

describe("ExpertTaskCard loading and error", () => {
  test("loading shows the card's shape", () => {
    render(<ExpertTaskCardSkeleton />);
    expect(
      screen.getByRole("status", { name: "Loading the task" }),
    ).toBeDefined();
  });

  test("an error says what did not load, in one line, and offers to try again", async () => {
    const onRetry = vi.fn();
    render(
      <ExpertTaskCardError context="this chat's tasks" onRetry={onRetry} />,
    );
    expect(screen.getByRole("alert").textContent).toBe(
      "Couldn't load this chat's tasks.Try again",
    );
    expect(screen.queryByRole("button", { name: /Report|Help/ })).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });
});
