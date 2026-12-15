import { getGetV2GetSessionMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import type { SessionDetailResponseMessagesItem } from "@/app/api/__generated__/models/sessionDetailResponseMessagesItem";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { copilotStreamErrorHandler } from "@/tests/integrations/copilot-sse";
import { screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  renderHost,
  resetChatRuntimes,
  STREAM_PATHS,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  typeAndSend,
} from "./sse-helpers";

// Alice started this chat and added Bob; Carol was in it and left. Bob is
// signed in. Shared chats are left out of the organizations rollout: nobody
// can add people to a chat, and a chat shows no people control, with
// organizations on too. A chat already shared still answers its turns one at
// a time.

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
  useAuth: () => ({
    user: { id: "bob" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));

const toast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return { ...actual, toast };
});

const streamPath = vi.hoisted(() => ({ runtime: false }));
const orgs = vi.hoisted(() => ({ enabled: false }));

vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) => {
      if (flag === actual.Flag.COPILOT_STREAM_RUNTIME)
        return streamPath.runtime;
      if (flag === actual.Flag.SHOW_ORG_SETTINGS) return orgs.enabled;
      return false;
    },
  };
});

const HISTORY: SessionDetailResponseMessagesItem[] = [
  {
    id: "row-0",
    role: "user",
    content: "Can you plan the offsite?",
    sequence: 0,
    author_user_id: "alice",
  },
  { id: "row-1", role: "assistant", content: "Here is a plan.", sequence: 1 },
  {
    id: "row-2",
    role: "user",
    content: "Add a team dinner",
    sequence: 2,
    author_user_id: "bob",
  },
  { id: "row-3", role: "assistant", content: "Dinner added.", sequence: 3 },
  // Saved before messages carried their author: the creator wrote it.
  {
    id: "row-4",
    role: "user",
    content: "Book the venue too",
    sequence: 4,
    author_user_id: null,
  },
  { id: "row-5", role: "assistant", content: "Venue booked.", sequence: 5 },
  {
    id: "row-6",
    role: "user",
    content: "Thanks everyone",
    sequence: 6,
    author_user_id: "carol",
  },
  { id: "row-7", role: "assistant", content: "Glad to help.", sequence: 7 },
];

const BUSY =
  "Otto is still answering someone else in this chat. Send this again once that reply finishes.";

function chatSession(creator: string, isMultiplayer: boolean) {
  return getGetV2GetSessionMockHandler200({
    id: TEST_SESSION_ID,
    created_at: "2026-12-03T00:00:00Z",
    updated_at: "2026-12-03T00:00:00Z",
    user_id: creator,
    chat_status: "idle",
    messages: HISTORY,
    has_more_messages: false,
    oldest_sequence: 0,
    active_stream: null,
    metadata: { dry_run: false, builder_graph_id: null },
    expert_id: null,
    organization_id: "org-1",
    team_id: null,
    is_multiplayer: isMultiplayer,
    background_pending: false,
  });
}

async function messageRow(text: string) {
  const row = (await screen.findByText(text)).closest("[data-message-id]");
  if (!(row instanceof HTMLElement)) throw new Error(`No row for "${text}"`);
  return row;
}

beforeEach(() => {
  resetChatRuntimes();
  toast.mockClear();
  orgs.enabled = false;
  sessionStorage.clear();
  useAuthStore.setState({
    user: { id: "bob", email: "bob@example.com", user_metadata: {} },
    isUserLoading: false,
    hasLoadedUser: true,
  });
});

afterEach(() => {
  resetChatRuntimes();
  server.resetHandlers();
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

describe.each(STREAM_PATHS)("a multiplayer chat on the %s path", (path) => {
  beforeEach(() => {
    streamPath.runtime = path === "stream runtime";
  });

  it.each([
    ["a private chat in an organization", "bob", false],
    ["a chat already shared", "alice", true],
  ])(
    "shows %s no people control, with organizations on",
    async (_, creator, isMultiplayer) => {
      orgs.enabled = true;
      renderHost({ sessionResponse: chatSession(creator, isMultiplayer) });
      await messageRow("Add a team dinner");

      expect(
        screen.queryByRole("button", { name: "People in this chat" }),
      ).toBeNull();
    },
  );

  it("says why a message was refused while Otto answers someone else, and gives it back", async () => {
    server.use(
      copilotStreamErrorHandler({
        baseUrl: TEST_BACKEND_BASE_URL,
        sessionId: TEST_SESSION_ID,
        status: 409,
        body: { detail: BUSY },
      }),
    );
    renderHost({ sessionResponse: chatSession("alice", true) });
    await messageRow("Add a team dinner");

    await typeAndSend("Also invite the design team");

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Message not sent",
          description: BUSY,
          variant: "destructive",
        }),
      ),
    );
    const composer = screen.getByLabelText(
      /chat message input/i,
    ) as HTMLTextAreaElement;
    await waitFor(() =>
      expect(composer.value).toBe("Also invite the design team"),
    );
  });
});
