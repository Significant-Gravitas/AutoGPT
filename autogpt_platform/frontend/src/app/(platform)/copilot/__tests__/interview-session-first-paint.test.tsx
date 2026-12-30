import { screen } from "@testing-library/react";
import type { UIMessage } from "ai";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getGetV2GetSessionMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getOrCreateCopilotChatRuntime } from "../copilotChatRegistry";
import {
  forgetInterviewSessions,
  isRememberedInterviewSession,
  rememberInterviewSession,
} from "../components/ChatMessagesContainer/InterviewSurfaceContext";
import {
  renderHost,
  resetChatRuntimes,
  sessionDetail,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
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
  "Lovely. ![logo](https://img.example/logo.png) See [our shop](https://link.example/shop)";

const SESSION_DELAY_MS = 600;

function seedRuntime() {
  const runtime = getOrCreateCopilotChatRuntime(TEST_SESSION_ID);
  runtime.chat.messages = [
    {
      id: "user-1",
      role: "user",
      parts: [{ type: "text", text: "Hi, we make candles." }],
    },
    {
      id: "reply-1",
      role: "assistant",
      parts: [{ type: "text", text: REPLY }],
    },
  ] as UIMessage[];
}

function delayedSession(kind?: string) {
  return getGetV2GetSessionMockHandler200(async () => {
    await new Promise((resolve) => setTimeout(resolve, SESSION_DELAY_MS));
    return detailOf(kind);
  });
}

function heldSession() {
  let release = () => {};
  const released = new Promise<void>((resolve) => {
    release = resolve;
  });
  const response = getGetV2GetSessionMockHandler200(async () => {
    await released;
    return detailOf();
  });
  return { response, release: () => release() };
}

function detailOf(kind?: string) {
  return sessionDetail({
    messages: [
      { role: "user", content: "Hi, we make candles.", sequence: 1 },
      { role: "assistant", content: REPLY, sequence: 2 },
    ],
    metadata: { dry_run: false, builder_graph_id: null, ...(kind && { kind }) },
  });
}

function watchForImages() {
  let seen = false;
  const check = () => {
    if (document.querySelector("img[src*='img.example']")) seen = true;
  };
  const observer = new MutationObserver(check);
  observer.observe(document.body, {
    childList: true,
    subtree: true,
    attributes: true,
  });
  return {
    seen: () => {
      check();
      return seen;
    },
    stop: () => observer.disconnect(),
  };
}

beforeEach(() => {
  resetChatRuntimes();
  forgetInterviewSessions();
});

afterEach(() => {
  resetChatRuntimes();
  forgetInterviewSessions();
});

describe("an interview opened on the copilot page from this tab", () => {
  it("shows its reply as plain text from the first paint", async () => {
    rememberInterviewSession(TEST_SESSION_ID);
    seedRuntime();
    const images = watchForImages();

    renderHost({ sessionResponse: delayedSession("onboarding_interview") });

    await screen.findByText(REPLY, undefined, { timeout: 5000 });
    await new Promise((resolve) => setTimeout(resolve, SESSION_DELAY_MS + 200));
    expect(screen.getByText(REPLY)).toBeDefined();
    expect(images.seen()).toBe(false);
    images.stop();
  });
});

describe("an interview opened on the copilot page from another tab", () => {
  it("is remembered once its session is read, for the rest of the tab", async () => {
    renderHost({ sessionResponse: delayedSession("onboarding_interview") });

    expect(isRememberedInterviewSession(TEST_SESSION_ID)).toBe(false);
    await vi.waitFor(
      () => expect(isRememberedInterviewSession(TEST_SESSION_ID)).toBe(true),
      { timeout: 5000 },
    );
  });

  it("leaves an ordinary chat unremembered once its session is read", async () => {
    seedRuntime();
    const images = watchForImages();

    renderHost({ sessionResponse: delayedSession() });

    await vi.waitFor(() => expect(images.seen()).toBe(true), { timeout: 5000 });
    await new Promise((resolve) => setTimeout(resolve, SESSION_DELAY_MS + 200));
    expect(isRememberedInterviewSession(TEST_SESSION_ID)).toBe(false);
    images.stop();
  });
});

describe("an ordinary chat opened on the copilot page from this tab", () => {
  it("formats its reply from the first paint, and draws its pictures once it is read", async () => {
    seedRuntime();
    const images = watchForImages();
    const session = heldSession();

    renderHost({ sessionResponse: session.response });

    try {
      await screen.findByText("our shop", undefined, { timeout: 5000 });
      expect(images.seen()).toBe(false);
    } finally {
      session.release();
    }
    await vi.waitFor(() => expect(images.seen()).toBe(true), { timeout: 5000 });
    images.stop();
  });
});
