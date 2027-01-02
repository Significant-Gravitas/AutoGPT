import { fireEvent, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import { getPostV2CreateSessionResponseMock200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";

import {
  EMPTY_COMPOSER_ID,
  SESSION_COMPOSER_ID,
} from "../components/SendAtReset/helpers";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { rememberHeldFollowUp } from "../helpers/heldFollowUps";
import {
  renderHost,
  resetChatRuntimes,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  waitForInputReady,
} from "./sse-helpers";

// At the chat page: what was typed stays, and what came back stands above it.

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
vi.mock("../helpers", async (importActual) => ({
  ...(await importActual<typeof import("../helpers")>()),
  getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
}));
vi.mock("@/lib/auth/actions", async (importActual) => ({
  ...(await importActual<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test-token" }),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isUserLoading: false, isLoggedIn: true }),
}));

// Each test draws the whole chat page, which takes its time on a busy runner.
const WHOLE_CHAT = { timeout: 30_000 };

const uploadAsked = vi.fn();
let failUpload = () => {};

beforeEach(() => {
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  window.sessionStorage.clear();
  useAuthStore.setState({ user: { id: "sam" } as User });
  // A new chat waits for a loaded organization to start in.
  useOrgTeamStore.setState({ activeOrgID: "org-1", isLoaded: true });
  server.use(
    http.get(/\/api\/proxy\/api\/home(?:\?.*)?$/, () =>
      HttpResponse.json(makeDashboard([])),
    ),
    http.post("*/api/chat/sessions", () =>
      HttpResponse.json(
        getPostV2CreateSessionResponseMock200({ id: TEST_SESSION_ID }),
      ),
    ),
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/workspace/files/upload`,
      async () => {
        uploadAsked();
        await new Promise<void>((resolve) => (failUpload = resolve));
        return HttpResponse.json({ detail: "down" }, { status: 500 });
      },
    ),
  );
});

afterEach(() => {
  failUpload();
  resetChatRuntimes();
  window.sessionStorage.clear();
});

function box() {
  return screen.getByLabelText<HTMLTextAreaElement>("Chat message input");
}

function type(value: string) {
  fireEvent.change(box(), { target: { value } });
}

it(
  "keeps them apart for a follow-up left behind in the chat",
  WHOLE_CHAT,
  async () => {
    const { unmount } = renderHost();
    await waitForInputReady();
    type("And the totals");
    unmount();
    rememberHeldFollowUp(TEST_SESSION_ID, "Use these prices");

    renderHost();
    await waitFor(() =>
      expect(box().value).toBe("Use these prices\n\nAnd the totals"),
    );
  },
);

it(
  "keeps them apart for a new chat's first message that fails",
  WHOLE_CHAT,
  async () => {
    renderHost({ newChat: true });
    await waitForInputReady();
    expect(box().id).toBe(EMPTY_COMPOSER_ID);
    const prices = new File(["x"], "prices.pdf", { type: "application/pdf" });
    fireEvent.paste(box(), {
      clipboardData: { files: [prices], items: [], getData: () => "" },
    });
    await screen.findByText("prices.pdf");
    type("Use these prices");
    fireEvent.submit(box().closest("form")!);
    await waitFor(() => expect(box().id).toBe(SESSION_COMPOSER_ID), {
      timeout: 8_000,
    });
    type("And the totals");

    await waitFor(() => expect(uploadAsked).toHaveBeenCalled());
    failUpload();
    await waitFor(() =>
      expect(box().value).toBe("Use these prices\n\nAnd the totals"),
    );
  },
);
