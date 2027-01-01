import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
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
        return streamSseResponse(assistantTextChunks("Got them."), {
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

/** What the message box holds, by its own form. */
function inBox(name: string) {
  return within(box().closest("form")!).queryByText(name);
}

function inChat(name: string) {
  return within(screen.getByRole("log")).queryByText(name);
}

function submit() {
  return screen.getByRole("button", { name: /submit/i });
}

async function attachAndSend(text: string) {
  await waitForInputReady();
  fireEvent.paste(box(), {
    clipboardData: { files: [PRICES], items: [], getData: () => "" },
  });
  await waitFor(() => expect(inBox("prices.pdf")).not.toBeNull());
  if (text) await userEvent.type(box(), text);
  await userEvent.click(submit());
}

describe.each(STREAM_PATHS)("a refused message on the %s path", (path) => {
  beforeEach(() => {
    streamPath.runtime = path === "stream runtime";
  });

  describe.each(REFUSALS)("%s", (status, body) => {
    it.each(["", "Use these prices"])(
      "goes back in the box whole, and out again from there, its words: %j",
      async (text) => {
        refusal = [status, body];
        renderHost();
        await attachAndSend(text);
        await waitFor(() => expect(sends).toHaveBeenCalledTimes(1));
        await waitFor(() => expect(inChat("prices.pdf")).toBeNull());
        await waitFor(() => expect(box().value).toBe(text));

        // At a usage limit a dialog opens over the chat.
        if (status === 429) {
          await screen.findByRole("dialog");
          await userEvent.keyboard("{Escape}");
          await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
        }

        // A second try tells whether the file is really there: on its way out
        // of the box, a file can still be seen for a moment.
        refusal = null;
        await waitFor(() => expect(submit()).toHaveProperty("disabled", false));
        await userEvent.click(submit());
        await waitFor(() => expect(sends).toHaveBeenCalledTimes(2));
        expect(sends.mock.calls[1][0]).toMatchObject({
          message: text,
          file_ids: ["file-1"],
        });
        // It is stored already.
        expect(uploads).toHaveBeenCalledTimes(1);
        await screen.findByText("Got them.");
      },
    );
  });
});
