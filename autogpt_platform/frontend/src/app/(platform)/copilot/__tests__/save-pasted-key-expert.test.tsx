import { getGetV1ListCredentialsMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { toast } from "@/components/molecules/Toast/use-toast";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { ChatContainer } from "../components/ChatContainer/ChatContainer";
import { CopilotModals } from "../components/CopilotModals/CopilotModals";
import { useCopilotUIStore } from "../store";

// In an expert's chat, the offer to save a pasted key names that expert, not
// Otto, and says what actually happens: the connection is saved to the
// account and shared with the expert.

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: () => false,
    useFlagStatus: () => ({ enabled: false, ready: true }),
  };
});

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: null, isUserLoading: false, isLoggedIn: true }),
}));

vi.mock("../components/ChatMessagesContainer/ChatMessagesContainer", () => ({
  ChatMessagesContainer: () => <div data-testid="chat-messages-container" />,
}));

vi.mock("@/components/molecules/Toast/use-toast", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return { ...actual, toast: vi.fn(actual.toast) };
});

class MockResizeObserver {
  observe() {}
  disconnect() {}
  unobserve() {}
}

// Assembled at run time so no secret scanner mistakes it for a leaked key.
const OPENAI_KEY = "sk-" + "proj-" + "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC1eF3hJ5";

const maria = {
  id: "expert-maria",
  name: "Maria",
  avatarUrl: null,
  role: "Marketing Strategist",
  isArchived: false,
  readOnlyReason: null,
};

const baseProps = {
  messages: [] as never[],
  status: "ready",
  error: undefined,
  isLoadingSession: false,
  isSessionError: false,
  isCreatingSession: false,
  isReconnecting: false,
  isRestoringActiveSession: false,
  restoreStatusMessage: null,
  activeStreamStartedAt: null,
  isUserStopping: false,
  isSyncing: false,
  onCreateSession: vi.fn(),
  onSend: vi.fn(),
  onStop: vi.fn(),
  onEnqueue: vi.fn(),
  queuedMessages: [],
  isUploadingFiles: false,
  hasMoreMessages: false,
  isLoadingMore: false,
  onLoadMore: vi.fn(),
  droppedFiles: [],
  onDroppedFilesConsumed: vi.fn(),
  createTeamId: null,
  onCreateTeamChange: vi.fn(),
  isTeamContextReady: true,
  canSelectCreateTeam: false,
};

function arrange() {
  const requests = { grants: [] as unknown[] };
  server.use(
    getGetV1ListCredentialsMockHandler([]),
    http.get("*/api/experts/:expertId/credentials", () =>
      HttpResponse.json([]),
    ),
    http.post("*/api/integrations/openai/credentials", async ({ request }) => {
      const body = (await request.json()) as { title: string };
      return HttpResponse.json(
        {
          id: "cred-openai",
          provider: "openai",
          type: "api_key",
          title: body.title,
          scopes: null,
          username: null,
        },
        { status: 201 },
      );
    }),
    http.post("*/api/experts/:expertId/credentials", async ({ request }) => {
      requests.grants.push(await request.json());
      return HttpResponse.json([]);
    }),
  );
  return requests;
}

function renderChat(expertIdentity: typeof maria | null) {
  return render(
    <>
      <ChatContainer
        {...baseProps}
        sessionId="session-1"
        expertIdentity={expertIdentity}
      />
      <CopilotModals />
    </>,
  );
}

async function pasteKey() {
  const user = userEvent.setup();
  await user.click(await screen.findByLabelText(/chat message input/i));
  await user.paste(`Use this key: ${OPENAI_KEY}`);
  return user;
}

beforeEach(() => {
  useCopilotUIStore.setState({ contextPanelExpert: null });
  vi.stubGlobal("ResizeObserver", MockResizeObserver);
  vi.mocked(toast).mockClear();
});

afterEach(() => {
  useCopilotUIStore.setState({ contextPanelExpert: null });
  vi.unstubAllGlobals();
});

describe("saving a pasted key", () => {
  test("in an expert's chat names the expert and shares the connection with them", async () => {
    const requests = arrange();
    renderChat(maria);
    const user = await pasteKey();

    const notice = screen.getByTestId("secret-paste-notice");
    const warning = await within(notice).findByText(
      /looks like an openai key/i,
    );
    expect(warning.textContent).toContain("To let Maria use it");
    expect(notice.textContent).not.toContain("Otto");

    await user.click(
      within(notice).getByRole("button", { name: "Save as a connection" }),
    );
    const dialog = await screen.findByRole("dialog");
    expect(dialog.textContent).toContain("saved to your account");
    expect(dialog.textContent).toContain("and shared with Maria");
    expect(dialog.textContent).toContain("which Maria can use");
    expect(dialog.textContent).not.toContain("Otto");

    await user.click(
      within(dialog).getByRole("button", { name: "Save connection" }),
    );

    await waitFor(() =>
      expect(requests.grants).toEqual([{ credential_ids: ["cred-openai"] }]),
    );
    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Saved to your account and shared with Maria",
        }),
      ),
    );
  });

  test("in an expert's chat leaves the box once shared, before the expert's list has refreshed", async () => {
    const requests = arrange();
    let heldRefreshes = 0;
    let release = () => {};
    const released = new Promise<void>((resolve) => {
      release = resolve;
    });
    server.use(
      http.get("*/api/experts/:expertId/credentials", async () => {
        if (requests.grants.length > 0) {
          heldRefreshes += 1;
          await released;
          heldRefreshes -= 1;
        }
        return HttpResponse.json([]);
      }),
    );
    renderChat(maria);
    const user = await pasteKey();
    await user.click(
      await screen.findByRole("button", { name: "Save as a connection" }),
    );
    await user.click(
      await screen.findByRole("button", { name: "Save connection" }),
    );

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() =>
      expect(screen.getByLabelText(/chat message input/i).textContent).toMatch(
        /^Use this key: OpenAI key \(/,
      ),
    );
    await waitFor(() => expect(heldRefreshes).toBeGreaterThan(0));

    release();
    await waitFor(() => expect(heldRefreshes).toBe(0));
  });

  test("in Otto's chat names Otto and shares it with no expert", async () => {
    const requests = arrange();
    renderChat(null);
    const user = await pasteKey();

    const notice = screen.getByTestId("secret-paste-notice");
    const warning = await within(notice).findByText(
      /looks like an openai key/i,
    );
    expect(warning.textContent).toContain("To let Otto use it");

    await user.click(
      within(notice).getByRole("button", { name: "Save as a connection" }),
    );
    const dialog = await screen.findByRole("dialog");
    expect(dialog.textContent).toContain("which Otto can use");
    expect(dialog.textContent).not.toContain("shared with");

    await user.click(
      within(dialog).getByRole("button", { name: "Save connection" }),
    );

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "Saved to your account" }),
      ),
    );
    expect(requests.grants).toEqual([]);
  });
});
