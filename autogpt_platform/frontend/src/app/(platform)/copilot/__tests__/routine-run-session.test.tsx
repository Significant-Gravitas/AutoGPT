import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  renderHost,
  resetChatRuntimes,
  TEST_BACKEND_BASE_URL,
} from "./sse-helpers";
import { RoutineRunNotice } from "../components/ChatContainer/components/RoutineRunNotice";

vi.mock("@/services/environment", async (importActual) => {
  const actual = await importActual<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: {
      ...actual.environment,
      getAGPTServerBaseUrl: () => TEST_BACKEND_BASE_URL,
    },
  };
});

vi.mock("../helpers", async (importActual) => {
  const actual = await importActual<typeof import("../helpers")>();
  return {
    ...actual,
    getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
  };
});

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isUserLoading: false, isLoggedIn: true }),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => ({
  ...(await importActual<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: () => false,
}));

const ASKS = "What else can I help with?";
const PICTURE = "https://pictures.example/a.png?x=1";
const HISTORY = [
  { role: "user", content: "Sum up the week.", sequence: 1 },
  {
    role: "assistant",
    content: `Two new ones. ![chart](${PICTURE})`,
    sequence: 2,
  },
];

function openSession(isRun: boolean) {
  renderHost({
    sessionOverride: {
      messages: HISTORY,
      metadata: {
        dry_run: false,
        builder_graph_id: null,
        team_routine_run: isRun,
      },
    },
  });
}

beforeEach(resetChatRuntimes);
afterEach(resetChatRuntimes);

describe("a run of a routine opened on the copilot page", () => {
  it("is read only, and links to another site's picture", async () => {
    openSession(true);

    const notice = await screen.findByTestId("routine-run-notice", undefined, {
      timeout: 5000,
    });
    expect(notice.textContent).toContain("nobody can write in it");
    expect(screen.queryByPlaceholderText(ASKS)).toBeNull();
    await screen.findByText("chart");
    expect(document.querySelector(`img[src="${PICTURE}"]`)).toBeNull();
    expect(
      document.querySelector('[data-streamdown="link"]')?.textContent,
    ).toBe("chart");
  });
});

describe("the notice in a run", () => {
  it("offers to stop it only while it is going", async () => {
    const onStop = vi.fn();
    const { rerender } = render(<RoutineRunNotice isRunning onStop={onStop} />);
    await userEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(onStop).toHaveBeenCalledOnce();

    rerender(<RoutineRunNotice isRunning={false} onStop={onStop} />);
    expect(screen.queryByRole("button")).toBeNull();
  });
});

describe("another chat", () => {
  it("takes messages and draws the picture", async () => {
    openSession(false);

    await screen.findByAltText("chart", undefined, { timeout: 5000 });
    expect(document.querySelector(`img[src="${PICTURE}"]`)).not.toBeNull();
    expect(screen.queryByPlaceholderText(ASKS)).not.toBeNull();
    expect(screen.queryByTestId("routine-run-notice")).toBeNull();
  });
});
