import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { server } from "@/mocks/mock-server";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";

import { SESSION_COMPOSER_ID } from "../components/SendAtReset/helpers";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { returnMessage, useReturnedMessagesStore } from "../returnedMessages";
import { useCopilotUIStore } from "../store";
import { getTurnRuntime } from "../stream/turnRuntime";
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
const INVOICES = {
  kind: "folder" as const,
  folderId: "folder-1",
  name: "Invoices",
  fileCount: 3,
  subfolderCount: 0,
};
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
let holdsRefusal = false;
let letGo = () => {};

beforeEach(() => {
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useReturnedMessagesStore.setState({ messages: {} });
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
        if (holdsRefusal)
          await new Promise<void>((resolve) => (letGo = resolve));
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
  letGo();
  holdsRefusal = false;
  resetChatRuntimes();
  streamPath.runtime = false;
  refusal = null;
  vi.clearAllMocks();
});

function box() {
  return screen.getByLabelText<HTMLTextAreaElement>("Chat message input");
}

function form() {
  return within(box().closest("form")!);
}

function inChat(name: string) {
  return within(screen.getByRole("log")).queryByText(name);
}

function submit() {
  return form().getByRole("button", { name: "Submit" });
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

      // With no words in the box, only a file turns the button on. Its chip
      // alone isn't enough: on its way out, it can be seen for a moment.
      await waitFor(() => expect(submit()).toHaveProperty("disabled", false));
      expect(await form().findByText("prices.pdf")).toBeDefined();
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
      const banner = screen.getByTestId("chat-error-banner");
      expect(banner.textContent).toContain("It's back in the composer.");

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

  it.each(REFUSALS)(
    "%s: comes back when the chat was closed as the refusal came, and five others opened",
    async (...answer) => {
      refusal = answer;
      holdsRefusal = true;
      const { unmount } = renderHost();
      await attachAndSend("Use these prices");
      await waitFor(() => expect(sends).toHaveBeenCalledTimes(1));
      unmount();
      letGo();
      await waitFor(() =>
        expect(
          useReturnedMessagesStore.getState().messages[TEST_SESSION_ID]?.[0]
            .text,
        ).toBe("Use these prices"),
      );
      for (const other of ["a", "b", "c", "d", "e"]) getTurnRuntime(other);

      renderHost();
      await waitFor(() => expect(box().value).toBe("Use these prices"));
      await form().findByText("prices.pdf");
      expect(inChat("prices.pdf")).toBeNull();
    },
    WHOLE_CHAT_MS,
  );

  it.each(REFUSALS)(
    "%s: says so also after an answer that failed",
    async (...answer) => {
      refusal = answer;
      renderHost({
        sessionOverride: {
          messages: [
            { role: "user", content: "Who is next?", sequence: 0 },
            {
              role: "assistant",
              content: "[__COPILOT_ERROR_f7a1__] The model is busy.",
              sequence: 1,
            },
          ],
        },
      });
      await screen.findByText(/The model is busy/);
      await attachAndSend("Use these prices");
      await waitFor(() => expect(sends).toHaveBeenCalledTimes(1));
      const banner = await screen.findByTestId("chat-error-banner");
      await within(banner).findByText(/It's back in the composer/);
    },
    WHOLE_CHAT_MS,
  );

  it.each(["open", "closed"])(
    "brings a folder back with its words, the chat %s",
    async (chat) => {
      refusal = REFUSALS[0];
      holdsRefusal = true;
      const { unmount } = renderHost();
      await waitForInputReady();
      // The box is filled as by a message that came back before.
      act(() =>
        returnMessage(TEST_SESSION_ID, {
          text: "Review the invoices",
          attachments: [INVOICES],
        }),
      );
      await form().findByText("Invoices");
      fireEvent.click(submit());
      await waitFor(() => expect(sends).toHaveBeenCalledTimes(1));
      expect(sends.mock.calls[0][0]).toMatchObject({
        message: "Review the invoices",
      });
      expect(box().value).toBe("");

      if (chat === "closed") unmount();
      letGo();
      if (chat === "closed") {
        await waitFor(() =>
          expect(
            useReturnedMessagesStore.getState().messages[TEST_SESSION_ID],
          ).toHaveLength(1),
        );
        renderHost();
      }
      await waitFor(() => expect(box().value).toBe("Review the invoices"));
      await form().findByText("Invoices");
      await waitFor(() => expect(inChat("Invoices")).toBeNull());
    },
    WHOLE_CHAT_MS,
  );

  it.each([
    ["", "Its files are back in the composer."],
    [
      "Use these prices",
      "It's back in the composer, above what you were typing.",
    ],
  ])(
    "goes above the next message being typed, and says so, its words: %j",
    async (text, sentence) => {
      refusal = REFUSALS[0];
      holdsRefusal = true;
      renderHost();
      await attachAndSend(text);
      await waitFor(() => expect(sends).toHaveBeenCalledTimes(1));
      expect(box().id).toBe(SESSION_COMPOSER_ID);
      fireEvent.change(box(), { target: { value: "And the totals" } });

      letGo();
      await waitFor(() => expect(inChat("prices.pdf")).toBeNull());
      const banner = await screen.findByTestId("chat-error-banner");
      await within(banner).findByText(sentence, { exact: false });
      expect(box().value).toBe(
        text ? `${text}\n\nAnd the totals` : "And the totals",
      );
      await form().findByText("prices.pdf");
    },
    WHOLE_CHAT_MS,
  );
});
