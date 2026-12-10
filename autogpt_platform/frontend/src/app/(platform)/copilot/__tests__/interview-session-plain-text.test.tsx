import { screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { forgetInterviewSessions } from "../components/ChatMessagesContainer/InterviewSurfaceContext";
import {
  renderHost,
  resetChatRuntimes,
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

const REPLY =
  "**Hand-poured** candles. See [our shop](https://link.example/shop) ![logo](https://img.example/logo.png)";

const HISTORY = [
  { role: "user", content: "Hi, we make candles.", sequence: 1 },
  { role: "assistant", content: REPLY, sequence: 2 },
];

function openSession(kind?: string) {
  renderHost({
    sessionOverride: {
      messages: HISTORY,
      metadata: {
        dry_run: false,
        builder_graph_id: null,
        ...(kind && { kind }),
      },
    },
  });
}

beforeEach(() => {
  resetChatRuntimes();
  forgetInterviewSessions();
});

afterEach(() => {
  resetChatRuntimes();
  forgetInterviewSessions();
});

describe("an interview session opened on the copilot page", () => {
  it("shows Otto's words as plain text", async () => {
    openSession("onboarding_interview");

    const reply = await screen.findByText(REPLY, undefined, { timeout: 5000 });
    const log = reply.closest('[role="log"]') ?? document.body;
    expect(
      log.querySelectorAll("[data-streamdown], strong, img, a, iframe"),
    ).toHaveLength(0);
    expect(reply.children).toHaveLength(0);
  });

  it("leaves each message's colour and size to the message, so the person's words stay readable on their bubble", async () => {
    openSession("onboarding_interview");

    const reply = await screen.findByText(REPLY, undefined, { timeout: 5000 });
    const log = reply.closest('[role="log"]') ?? document.body;
    const words = [...log.querySelectorAll("p.whitespace-pre-wrap")];

    expect(words.length).toBeGreaterThan(1);
    for (const paragraph of words) {
      expect(paragraph.className).not.toMatch(/text-/);
    }
  });
});

describe("an ordinary session on the copilot page", () => {
  it("formats Otto's words as before", async () => {
    openSession();

    await waitFor(
      () =>
        expect(
          document.querySelector('[data-streamdown="link"]'),
        ).not.toBeNull(),
      { timeout: 5000 },
    );
    expect(screen.queryByText(REPLY)).toBeNull();
  });
});
