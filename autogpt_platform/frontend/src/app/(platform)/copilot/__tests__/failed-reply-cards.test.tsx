import {
  getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler,
  getGetV2GetPendingReviewsForChatSessionMockHandler,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import type { SessionDetailResponseMessagesItem } from "@/app/api/__generated__/models/sessionDetailResponseMessagesItem";
import { server } from "@/mocks/mock-server";
import { screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import {
  renderHost,
  resetChatRuntimes,
  STREAM_PATHS,
  TEST_BACKEND_BASE_URL,
} from "./sse-helpers";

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
  return { ...actual, getCopilotAuthHeaders: async () => ({}) };
});
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "test-user" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
const streamPath = vi.hoisted(() => ({ runtime: false }));
vi.mock("@/services/feature-flags/use-get-flag", () => ({
  Flag: {
    CHAT_MODE_OPTION: "CHAT_MODE_OPTION",
    COPILOT_STREAM_RUNTIME: "copilot-stream-runtime",
  },
  useGetFlag: (flag: string) =>
    flag === "copilot-stream-runtime" ? streamPath.runtime : false,
}));
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({ isPaymentEnabled: false, isResolved: true }),
}));

const ANSWER = "Let me check your files. Found 3 issues.";
// What a turn wrote before it failed: the words the earlier answer opens with.
const PARTIAL = "Let me check";
const FAILURE = "The AI service stopped answering. Please try again.";
const RETRYABLE_ERROR = `[__COPILOT_RETRYABLE_ERROR_a9c2__] ${FAILURE}`;

type Row = [role: string, content: string, metadata?: Record<string, unknown>];

/** Reload a chat whose backend saved these rows, in this order. */
function reloadChat(...rows: Row[]) {
  const messages: SessionDetailResponseMessagesItem[] = rows.map(
    ([role, content, metadata], sequence) => ({
      id: `row-${sequence}`,
      role,
      content,
      sequence,
      ...(metadata ? { metadata } : {}),
    }),
  );
  renderHost({ sessionOverride: { messages } });
}

function resetStores() {
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.setState({ initialPrompt: null });
  window.localStorage.clear();
}

beforeEach(() => {
  resetStores();
  server.use(
    getGetV2GetPendingReviewsForChatSessionMockHandler([]),
    getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler([]),
  );
});

afterEach(resetStores);

describe.each(STREAM_PATHS)("a reloaded chat, on the %s path", (path) => {
  beforeEach(() => {
    streamPath.runtime = path === "stream runtime";
  });

  it("shows a failed reply's card with Try Again when its words open an earlier answer", async () => {
    reloadChat(
      ["user", "Check my files"],
      ["assistant", ANSWER],
      ["user", "Check them again"],
      ["assistant", PARTIAL],
      ["assistant", RETRYABLE_ERROR],
    );

    expect(
      await screen.findByText(FAILURE, undefined, { timeout: 5000 }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Try Again" })).toBeDefined();
  }, 20_000);

  it("shows a paused reply's card when its words open an earlier answer", async () => {
    reloadChat(
      ["user", "Check my files"],
      ["assistant", ANSWER],
      ["user", "Check them again"],
      ["assistant", PARTIAL],
      ["assistant", "Paused.", { turn_paused: { reason: "task" } }],
    );

    expect(
      await screen.findByText(
        "Paused · this task reached its size limit",
        undefined,
        { timeout: 5000 },
      ),
    ).toBeDefined();
  }, 20_000);

  it.each([
    ["an error", RETRYABLE_ERROR],
    ["a stop", "[__COPILOT_ERROR_f7a1__] Execution stopped by user"],
    ["a note", "[__COPILOT_SYSTEM_e3b0__] Otto stopped here."],
  ])(
    "shows every word of an answer that opens like the reply before it, cut short by %s",
    async (_, card) => {
      reloadChat(
        ["user", "Check my files"],
        ["assistant", PARTIAL],
        ["assistant", card],
        ["user", "Check my files"],
        ["assistant", ANSWER],
      );

      expect(
        await screen.findByText(ANSWER, undefined, { timeout: 5000 }),
      ).toBeDefined();
    },
    20_000,
  );
});
