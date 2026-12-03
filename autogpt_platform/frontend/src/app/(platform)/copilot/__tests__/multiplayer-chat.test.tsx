import {
  getGetV2GetSessionMockHandler200,
  getGetV2ListParticipantsMockHandler200,
  getGetV2PreviewSharedCopyMockHandler200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetV2ListOrganizationMembersMockHandler200 } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { SessionDetailResponseMessagesItem } from "@/app/api/__generated__/models/sessionDetailResponseMessagesItem";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { copilotStreamErrorHandler } from "@/tests/integrations/copilot-sse";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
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
// signed in.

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

function multiplayerChat() {
  return [
    chatSession("alice", true),
    getGetV2ListParticipantsMockHandler200({
      is_multiplayer: true,
      owner_user_id: "alice",
      participants: [
        {
          user_id: "alice",
          role: "owner",
          name: "Alice Smith",
          email: "alice@example.com",
          joined_at: new Date("2026-12-01T00:00:00Z"),
        },
        {
          user_id: "bob",
          role: "member",
          name: "Bob Jones",
          email: "bob@example.com",
          joined_at: new Date("2026-12-02T00:00:00Z"),
        },
      ],
      max_participants: 20,
    }),
  ];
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

  it("names who sent other people's messages and leaves yours as they were", async () => {
    const [session, participants] = multiplayerChat();
    server.use(participants);
    renderHost({ sessionResponse: session });

    const fromAlice = await messageRow("Can you plan the offsite?");
    expect(await within(fromAlice).findByText("Alice Smith")).toBeDefined();
    expect(
      within(await messageRow("Book the venue too")).getByText("Alice Smith"),
    ).toBeDefined();
    expect(
      within(await messageRow("Thanks everyone")).getByText(
        "Someone who left this chat",
      ),
    ).toBeDefined();

    const yours = await messageRow("Add a team dinner");
    expect(within(yours).queryByText("Bob Jones")).toBeNull();
    expect(within(yours).queryByText("Someone who left this chat")).toBeNull();
    expect(
      within(await messageRow("Here is a plan.")).queryByText("Alice Smith"),
    ).toBeNull();
    // The people in it are a click away, even without organizations on.
    expect(
      screen.getByRole("button", { name: "People in this chat" }),
    ).toBeDefined();
  });

  it("says why a message was refused while Otto answers someone else, and gives it back", async () => {
    const [session, participants] = multiplayerChat();
    server.use(
      participants,
      copilotStreamErrorHandler({
        baseUrl: TEST_BACKEND_BASE_URL,
        sessionId: TEST_SESSION_ID,
        status: 409,
        body: { detail: BUSY },
      }),
    );
    renderHost({ sessionResponse: session });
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

  it("opens a private chat's people from the header and offers to share it as a new chat", async () => {
    orgs.enabled = true;
    server.use(
      getGetV2ListParticipantsMockHandler200({
        is_multiplayer: false,
        owner_user_id: "bob",
        participants: [],
        max_participants: 20,
      }),
      getGetV2ListOrganizationMembersMockHandler200([]),
      getGetV2PreviewSharedCopyMockHandler200({
        message_count: 8,
        tools_used: {},
      }),
    );
    renderHost({ sessionResponse: chatSession("bob", false) });
    const yours = await messageRow("Add a team dinner");
    // A private chat names no one.
    expect(within(yours).queryByText("Bob Jones")).toBeNull();

    fireEvent.click(
      screen.getByRole("button", { name: "People in this chat" }),
    );

    expect(
      await screen.findByText("Only you can see this chat so far."),
    ).toBeDefined();
    expect(await screen.findByText("8 messages go with it.")).toBeDefined();
    fireEvent.click(screen.getByRole("radio", { name: "From a message" }));
    fireEvent.click(screen.getByRole("combobox", { name: "Start from" }));
    expect(
      await screen.findByRole("option", { name: "Can you plan the offsite?" }),
    ).toBeDefined();
    expect(
      screen.getByRole("option", { name: "Thanks everyone" }),
    ).toBeDefined();
  });
});
