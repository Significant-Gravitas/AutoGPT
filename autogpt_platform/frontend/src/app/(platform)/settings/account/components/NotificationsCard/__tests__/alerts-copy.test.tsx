import { afterEach, describe, expect, test, vi } from "vitest";
import { render, screen } from "@/tests/integrations/test-utils";
import { NotificationsCard } from "../NotificationsCard";

const flags = vi.hoisted(() => ({ tasks: false }));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) =>
      flag === actual.Flag.EXPERT_TASKS ? flags.tasks : false,
  };
});

afterEach(() => {
  flags.tasks = false;
});

function renderCard() {
  render(
    <NotificationsCard
      values={{
        briefingFrequency: "WEEKLY",
        alertsEnabled: true,
        storeVerdictsEnabled: false,
      }}
      onBriefingFrequencyChange={vi.fn()}
      onAlertsChange={vi.fn()}
      onStoreVerdictsChange={vi.fn()}
    />,
  );
}

const TODAY =
  "Only when something is waiting on you — never for a successful run. At most two a day.";

describe("What the Alerts switch says it covers", () => {
  test("with tasks off, today's words", () => {
    renderCard();

    expect(screen.getByText(TODAY)).toBeDefined();
    expect(screen.queryByText(/task updates from your Experts/)).toBeNull();
  });

  test("with tasks on, it also names your Experts' task updates", () => {
    flags.tasks = true;
    renderCard();

    expect(
      screen.getByText(
        "When something is waiting on you, and task updates from your Experts: a task that needs you, or a result that's ready. Never just because a workflow ran.",
      ),
    ).toBeDefined();
    expect(screen.queryByText(TODAY)).toBeNull();
  });
});
