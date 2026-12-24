import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import { setTrialUser } from "@/tests/integrations/trial-fixtures";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { TaskGroups } from "../components/WalletTaskGroups";
import { TaskGroup } from "../helpers";

const confetti = vi.fn();
vi.mock("canvas-confetti", () => ({
  default: (...args: unknown[]) => confetti(...args),
}));

const updateState = vi.fn();
const state = {
  completedSteps: ["MARKETPLACE_ADD_AGENT"] as string[],
  heldRewards: [] as string[],
  notified: [] as string[],
};

vi.mock(
  "@/providers/onboarding/onboarding-provider",
  async (importOriginal) => {
    const actual =
      await importOriginal<
        typeof import("@/providers/onboarding/onboarding-provider")
      >();
    return { ...actual, useOnboarding: () => ({ state, updateState }) };
  },
);

const groups: TaskGroup[] = [
  {
    name: "First Wins",
    details: "",
    tasks: [
      {
        id: "MARKETPLACE_ADD_AGENT",
        name: "Get an agent from the marketplace",
        amount: 1,
        details: "",
      },
      {
        id: "SCHEDULE_AGENT",
        name: "Schedule your first agent",
        amount: 1,
        details: "",
      },
    ],
  },
];

beforeEach(() => {
  // happy-dom has no layout, so the panel's scroll-into-view is a no-op here.
  Element.prototype.scrollIntoView = vi.fn();
  setTrialUser();
  state.heldRewards = [];
  state.notified = [];
});

afterEach(() => {
  setTrialUser(null);
  confetti.mockClear();
  updateState.mockClear();
});

it("reads a held reward as held, and does not celebrate it", async () => {
  state.heldRewards = ["MARKETPLACE_ADD_AGENT"];

  render(<TaskGroups groups={groups} />);

  expect(screen.getByText("$1.00 on hold")).toBeDefined();
  expect(screen.getByLabelText("on hold")).toBeDefined();
  expect(screen.getByRole("alert").textContent).toContain(
    "Verify your email address",
  );
  expect(
    screen.getByRole("button", { name: /Resend verification email/ }),
  ).toBeDefined();
  // The celebration waits for the credit: nothing fired, and the task is not
  // marked notified, so the sign-in that pays it still gets the confetti.
  await new Promise((done) => setTimeout(done, 400));
  expect(confetti).not.toHaveBeenCalled();
  expect(updateState).not.toHaveBeenCalled();
});

it("does not ask a verified user to verify for a held reward", () => {
  act(() =>
    useAuthStore.setState((auth) => ({
      user: auth.user && { ...auth.user, email_verified: true },
    })),
  );
  state.heldRewards = ["MARKETPLACE_ADD_AGENT"];

  render(<TaskGroups groups={groups} />);

  expect(screen.getByText("$1.00 on hold")).toBeDefined();
  expect(screen.getByText(/adding the credits on hold/)).toBeDefined();
  expect(screen.queryByText(/Verify your email/)).toBeNull();
  expect(
    screen.queryByRole("button", { name: /Resend verification email/ }),
  ).toBeNull();
});

it("celebrates the same reward once it is paid", async () => {
  render(<TaskGroups groups={groups} />);

  expect(screen.queryByText("$1.00 on hold")).toBeNull();
  expect(screen.queryByRole("alert")).toBeNull();
  await waitFor(() => expect(confetti).toHaveBeenCalled());
  expect(updateState).toHaveBeenCalledWith({
    notified: ["MARKETPLACE_ADD_AGENT"],
  });
});
