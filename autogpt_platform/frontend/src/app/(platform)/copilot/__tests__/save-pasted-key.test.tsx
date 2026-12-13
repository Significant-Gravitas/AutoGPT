import { getGetV1ListCredentialsMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { toast } from "@/components/molecules/Toast/use-toast";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { server } from "@/mocks/mock-server";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { expectTypingKept } from "@/tests/integrations/typing";
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  renderHost,
  resetChatRuntimes,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  waitForInputReady,
} from "./sse-helpers";

// A key pasted into the chat box can be saved as a connection before the
// message goes out; the message then names the connection, and no request
// the chat sends carries the key.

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

vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return { ...actual, useGetFlag: () => false };
});

vi.mock("@/components/molecules/Toast/use-toast", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return { ...actual, toast: vi.fn(actual.toast) };
});

// Assembled at run time so no secret scanner mistakes it for a leaked key.
const OPENAI_KEY = "sk-" + "proj-" + "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC1eF3hJ5";
const CREDENTIAL_ID = "cred-openai-from-chat";
const NAME = /^OpenAI key \(from chat, \d{1,2} \w{3,4}\)$/;

interface Requests {
  /** Every request body the chat stream received, as sent. */
  streamBodies: string[];
  /** Every credential the page asked the server to create. */
  created: { provider: string; body: Record<string, unknown> }[];
}

function arrange(): Requests {
  const requests: Requests = { streamBodies: [], created: [] };
  server.use(
    getGetV1ListCredentialsMockHandler([]),
    http.post(
      "*/api/internal/integrations/:provider/credentials",
      async (info) => {
        const body = (await info.request.json()) as Record<string, unknown>;
        requests.created.push({
          provider: String(info.params.provider),
          body,
        });
        return HttpResponse.json(
          {
            id: CREDENTIAL_ID,
            provider: body.provider,
            type: "api_key",
            title: body.title,
            scopes: null,
            username: null,
          },
          { status: 201 },
        );
      },
    ),
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/internal/chat/sessions/${TEST_SESSION_ID}/stream`,
      async ({ request }) => {
        requests.streamBodies.push(await request.text());
        return streamSseResponse(assistantTextChunks("On it."), {
          abortSignal: request.signal,
        });
      },
    ),
  );
  return requests;
}

function composer() {
  return screen.getByLabelText(/chat message input/i);
}

async function pasteIntoComposer(text: string) {
  await waitForInputReady();
  const user = userEvent.setup();
  await user.click(composer());
  await user.paste(text);
  return user;
}

function sentMessages(requests: Requests) {
  return requests.streamBodies.map(
    (body) => (JSON.parse(body) as { message: string }).message,
  );
}

beforeEach(() => {
  resetChatRuntimes();
  vi.mocked(toast).mockClear();
});

afterEach(() => {
  resetChatRuntimes();
  server.resetHandlers();
});

describe("a key pasted into the chat box", () => {
  it("saves as a connection, and the message sent names it instead of holding the key", async () => {
    const requests = arrange();
    renderHost();
    const user = await pasteIntoComposer(
      `Use this key: ${OPENAI_KEY} for invoices`,
    );

    const notice = screen.getByTestId("secret-paste-notice");
    await within(notice).findByText(/this looks like an openai key/i);
    // The warning only reads the text: typing next to the key keeps the
    // caret and the composition where they were.
    await expectTypingKept(composer() as HTMLTextAreaElement, "Please ", 0);

    await user.click(
      within(notice).getByRole("button", { name: "Save as a connection" }),
    );
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("OpenAI")).toBeDefined();
    // Enough of the key to recognise it, not the key.
    expect(dialog.textContent).not.toContain(OPENAI_KEY);
    expect(
      within(dialog)
        .getByText(/^sk-proj-…/)
        .closest(`.${HIDDEN_FROM_REPLAY}`),
    ).not.toBeNull();
    const name = within(dialog).getByLabelText("Name") as HTMLInputElement;
    expect(name.value).toMatch(NAME);
    await expectTypingKept(name, " work");
    const savedName = name.value;

    await user.click(
      within(dialog).getByRole("button", { name: "Save connection" }),
    );

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(requests.created).toEqual([
      {
        provider: "openai",
        body: {
          provider: "openai",
          type: "api_key",
          title: savedName,
          api_key: OPENAI_KEY,
        },
      },
    ]);

    // The box shows the connection's name where the key was.
    await waitFor(() =>
      expect(composer().textContent).toBe(
        `Please Use this key: ${savedName} for invoices`,
      ),
    );
    expect(composer().textContent).not.toContain(OPENAI_KEY);
    expect(composer().classList).toContain(HIDDEN_FROM_REPLAY);
    expect(within(notice).queryByText(/looks like/i)).toBeNull();
    // Typing goes on after the name.
    // The caret sits right after the name, not at the end of the message.
    await waitFor(() => expect(document.activeElement).toBe(composer()));
    await user.keyboard(" now");
    await waitFor(() =>
      expect(composer().textContent).toBe(
        `Please Use this key: ${savedName} now for invoices`,
      ),
    );

    await user.click(screen.getByRole("button", { name: /submit/i }));

    await waitFor(() => expect(requests.streamBodies).toHaveLength(1));
    expect(sentMessages(requests)).toEqual([
      `Please Use this key: [${savedName}](credential://openai/${CREDENTIAL_ID}) now for invoices`,
    ]);
    expect(requests.streamBodies[0]).not.toContain(OPENAI_KEY);
  });

  it("leaves the box once saved, before the list of connections has refreshed", async () => {
    const requests = arrange();
    let heldRefreshes = 0;
    let release = () => {};
    const released = new Promise<void>((resolve) => {
      release = resolve;
    });
    server.use(
      http.get("*/api/internal/integrations/credentials", async () => {
        if (requests.created.length > 0) {
          heldRefreshes += 1;
          await released;
          heldRefreshes -= 1;
        }
        return HttpResponse.json([]);
      }),
    );
    renderHost();
    const user = await pasteIntoComposer(`Use this key: ${OPENAI_KEY}`);
    await user.click(
      await screen.findByRole("button", { name: "Save as a connection" }),
    );
    await user.click(
      await screen.findByRole("button", { name: "Save connection" }),
    );

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() =>
      expect(composer().textContent).toMatch(/^Use this key: OpenAI key \(/),
    );
    await waitFor(() => expect(heldRefreshes).toBeGreaterThan(0));

    release();
    await waitFor(() => expect(heldRefreshes).toBe(0));
  });

  it("is sent as typed, key included, when the offer is ignored", async () => {
    const requests = arrange();
    renderHost();
    const user = await pasteIntoComposer(`Use this key: ${OPENAI_KEY}`);
    await screen.findByRole("button", { name: "Save as a connection" });

    await user.click(screen.getByRole("button", { name: /submit/i }));

    await waitFor(() => expect(requests.streamBodies).toHaveLength(1));
    expect(sentMessages(requests)).toEqual([`Use this key: ${OPENAI_KEY}`]);
    expect(requests.created).toEqual([]);
  });

  it("stays in the box as pasted when the dialog is cancelled", async () => {
    const requests = arrange();
    renderHost();
    const user = await pasteIntoComposer(`Use this key: ${OPENAI_KEY}`);
    await user.click(
      await screen.findByRole("button", { name: "Save as a connection" }),
    );
    const dialog = await screen.findByRole("dialog");

    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect((composer() as HTMLTextAreaElement).value).toBe(
      `Use this key: ${OPENAI_KEY}`,
    );
    expect(requests.created).toEqual([]);
    expect(requests.streamBodies).toEqual([]);
  });

  it("keeps the key in the box when saving fails", async () => {
    const requests = arrange();
    server.use(
      http.post("*/api/internal/integrations/:provider/credentials", () =>
        HttpResponse.json({ detail: "Server error" }, { status: 500 }),
      ),
    );
    renderHost();
    const user = await pasteIntoComposer(`Use this key: ${OPENAI_KEY}`);
    await user.click(
      await screen.findByRole("button", { name: "Save as a connection" }),
    );
    const dialog = await screen.findByRole("dialog");

    await user.click(
      within(dialog).getByRole("button", { name: "Save connection" }),
    );

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Couldn't save the connection" }),
      ),
    );
    expect(screen.getByRole("dialog")).toBeDefined();
    expect((composer() as HTMLTextAreaElement).value).toBe(
      `Use this key: ${OPENAI_KEY}`,
    );
    expect(requests.streamBodies).toEqual([]);
  });
});
