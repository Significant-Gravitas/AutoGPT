import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { server } from "@/mocks/mock-server";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";

import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import {
  renderHost,
  resetChatRuntimes,
  STREAM_PATHS,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  waitForInputReady,
} from "./sse-helpers";

// The server can refuse a message after its files have been uploaded. It saved
// nothing then, so the message goes back in the box whole, files included.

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
const streamPath = vi.hoisted(() => ({ runtime: false }));
vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => ({
  ...(await importActual<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: (flag: string) =>
    flag === "copilot-stream-runtime" && streamPath.runtime,
}));

const PRICES = new File(["x"], "prices.pdf", { type: "application/pdf" });
const REFUSALS: [number, unknown][] = [
  [402, { detail: "This organization needs a plan." }],
  [409, { detail: "Otto is still answering someone else." }],
  [429, { detail: "You've reached your daily usage limit." }],
];

// Each test draws the whole chat page, which takes its time on a busy runner.
const WHOLE_CHAT_MS = 30_000;

const uploads = vi.fn();
const sends = vi.fn();
let refusal: [number, unknown] | null = null;

beforeEach(() => {
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.getState().clearRecoveredDraft();
  server.use(
    http.post(`${TEST_BACKEND_BASE_URL}/api/workspace/files/upload`, () => {
      uploads();
      return HttpResponse.json({
        file_id: "file-1",
        name: "prices.pdf",
        path: "/prices.pdf",
        mime_type: "application/pdf",
        size_bytes: 1,
      });
    }),
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}/stream`,
      async ({ request }) => {
        sends(await request.clone().json());
        if (refusal)
          return HttpResponse.json(refusal[1] as object, {
            status: refusal[0],
          });
        return streamSseResponse(assistantTextChunks("Received."), {
          abortSignal: request.signal,
        });
      },
    ),
  );
});

afterEach(() => {
  streamPath.runtime = false;
  refusal = null;
  vi.clearAllMocks();
});

function box() {
  return screen.getByLabelText<HTMLTextAreaElement>(/chat message input/i);
}

function form() {
  return within(box().closest("form")!);
}

function inChat(name: string) {
  return within(screen.getByRole("log")).queryByText(name);
}

function submit() {
  return form().getByRole("button", { name: /submit/i });
}

async function attachAndSend(text: string) {
  await waitForInputReady();
  fireEvent.paste(box(), {
    clipboardData: { files: [PRICES], items: [], getData: () => "" },
  });
  await form().findByText("prices.pdf");
  fireEvent.change(box(), { target: { value: text } });
  fireEvent.click(submit());
}

async function expectRefused() {
  await waitFor(() => expect(sends).toHaveBeenCalledTimes(1));
  await waitFor(() => expect(inChat("prices.pdf")).toBeNull());
}

describe.each(STREAM_PATHS)("a refused message on the %s path", (path) => {
  beforeEach(() => {
    streamPath.runtime = path === "stream runtime";
  });

  it.each(REFUSALS)(
    "%s: a file without words is back",
    async (...answer) => {
      refusal = answer;
      renderHost();
      await attachAndSend("");
      await expectRefused();
      // The dialog about a usage limit keeps the box off until it is closed.
      if (answer[0] === 429)
        fireEvent.keyDown(await screen.findByRole("dialog"), { key: "Escape" });

      // With no words in the box, only a file turns the button on. Looking for
      // its name isn't enough: on its way out, a file can be seen for a moment.
      await waitFor(() => expect(submit()).toHaveProperty("disabled", false));
      expect(box().value).toBe("");
    },
    WHOLE_CHAT_MS,
  );

  it(
    "goes out again whole, with no second upload",
    async () => {
      refusal = REFUSALS[0];
      renderHost();
      await attachAndSend("Use these prices");
      await expectRefused();
      await waitFor(() => expect(box().value).toBe("Use these prices"));

      refusal = null;
      fireEvent.click(submit());
      await waitFor(() => expect(sends).toHaveBeenCalledTimes(2));
      expect(sends.mock.calls[1][0]).toMatchObject({
        message: "Use these prices",
        file_ids: ["file-1"],
      });
      expect(uploads).toHaveBeenCalledTimes(1);
      // One word, as the chat shows an answer word by word.
      await screen.findByText("Received.", undefined, { timeout: 8_000 });
    },
    WHOLE_CHAT_MS,
  );
});
