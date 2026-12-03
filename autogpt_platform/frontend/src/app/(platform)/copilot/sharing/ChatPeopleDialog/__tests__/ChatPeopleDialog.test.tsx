import {
  getDeleteV2RemoveParticipantMockHandler200,
  getGetV2ListParticipantsMockHandler200,
  getGetV2PreviewSharedCopyMockHandler200,
  getPostV2AddParticipantsMockHandler200,
  getPostV2CreateSharedCopyMockHandler200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetV2ListOrganizationMembersMockHandler200 } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { ChatParticipant } from "@/app/api/__generated__/models/chatParticipant";
import type { ChatParticipantsResponse } from "@/app/api/__generated__/models/chatParticipantsResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { SharedCopyPreview } from "@/app/api/__generated__/models/sharedCopyPreview";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import type { UIMessage } from "ai";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatPeopleDialog } from "../ChatPeopleDialog";

const toast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: (...args: unknown[]) => toast(...args),
  useToast: () => ({ toast, dismiss: vi.fn() }),
}));

const SESSION_ID = "chat-1";
const JOINED = new Date("2026-12-01T00:00:00Z");

function person(
  user_id: string,
  name: string,
  role: ChatParticipant["role"] = "member",
): ChatParticipant {
  return {
    user_id,
    role,
    name,
    email: `${user_id}@example.com`,
    joined_at: JOINED,
  };
}

const ALICE = person("alice", "Alice Smith", "owner");
const BOB = person("bob", "Bob Jones");
const CAROL = person("carol", "Carol Diaz");

function inChat(participants: ChatParticipant[]): ChatParticipantsResponse {
  return {
    is_multiplayer: participants.length > 0,
    owner_user_id: "alice",
    participants,
    max_participants: 20,
  };
}

function member(
  user_id: string,
  name: string | null,
  email = `${user_id}@example.com`,
): OrgMemberResponse {
  return {
    id: `member-${user_id}`,
    user_id,
    email,
    name,
    is_owner: false,
    is_admin: false,
    is_billing_manager: false,
    joined_at: JOINED,
  };
}

const MEMBERS = [
  member("alice", "Alice Smith"),
  member("bob", "Bob Jones"),
  member("carol", "Carol Diaz"),
  member("dan", null),
];

// Two of Alice's own messages, as a reload names them.
const PRIVATE_HISTORY: UIMessage[] = [
  {
    id: `${SESSION_ID}-seq-0`,
    role: "user",
    parts: [{ type: "text", text: "Plan the offsite" }],
  },
  {
    id: `${SESSION_ID}-seq-1`,
    role: "assistant",
    parts: [{ type: "text", text: "Here is a plan." }],
  },
  {
    id: `${SESSION_ID}-seq-4`,
    role: "user",
    parts: [{ type: "text", text: "Now book the venue" }],
  },
];

function signIn(id: string) {
  useAuthStore.setState({
    user: { id, email: `${id}@example.com`, user_metadata: {} },
    isUserLoading: false,
    hasLoadedUser: true,
  });
}

function renderDialog({
  messages = [],
  onUrlUpdate = vi.fn(),
}: {
  messages?: UIMessage[];
  onUrlUpdate?: (event: UrlUpdateEvent) => void;
} = {}) {
  render(
    <NuqsTestingAdapter
      searchParams={`?sessionId=${SESSION_ID}`}
      onUrlUpdate={onUrlUpdate}
    >
      <ChatPeopleDialog
        sessionId={SESSION_ID}
        organizationId="org-1"
        teamId={null}
        messages={messages}
        open
        onOpenChange={vi.fn()}
      />
    </NuqsTestingAdapter>,
  );
}

function lastSessionId(onUrlUpdate: ReturnType<typeof vi.fn>) {
  const event = onUrlUpdate.mock.calls.at(-1)?.[0] as
    | UrlUpdateEvent
    | undefined;
  return event?.searchParams.get("sessionId");
}

afterEach(() => {
  server.resetHandlers();
  toast.mockReset();
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

describe("the people in a chat", () => {
  it("lists them, names who started it, and adds someone from the organization", async () => {
    signIn("alice");
    let added: unknown = null;
    server.use(
      getGetV2ListParticipantsMockHandler200(inChat([ALICE, BOB])),
      getGetV2ListOrganizationMembersMockHandler200(MEMBERS),
      getPostV2AddParticipantsMockHandler200(async ({ request }) => {
        added = await request.json();
        return inChat([ALICE, BOB, CAROL]);
      }),
    );
    renderDialog();
    const user = userEvent.setup();

    const people = await screen.findByRole("list", {
      name: "People in this chat",
    });
    expect(within(people).getByText("Alice Smith (you)")).toBeDefined();
    expect(within(people).getByText("Started this chat")).toBeDefined();
    expect(
      within(people).getByRole("button", { name: "Remove Bob Jones" }),
    ).toBeDefined();

    // Only people who aren't in the chat yet can be picked.
    const candidates = await screen.findByRole("list", {
      name: "People you can add",
    });
    expect(within(candidates).getAllByRole("checkbox")).toHaveLength(2);
    await user.click(
      within(candidates).getByRole("checkbox", {
        name: "Carol Diaz, carol@example.com",
      }),
    );
    await user.click(screen.getByRole("button", { name: "Add to chat" }));

    await waitFor(() => expect(added).toEqual({ user_ids: ["carol"] }));
    expect(await within(people).findByText("Carol Diaz")).toBeDefined();
  });

  it("lets someone who was added leave, and goes back to a new chat", async () => {
    signIn("bob");
    let removed: unknown = null;
    server.use(
      getGetV2ListParticipantsMockHandler200(inChat([ALICE, BOB])),
      getGetV2ListOrganizationMembersMockHandler200(MEMBERS),
      getDeleteV2RemoveParticipantMockHandler200(({ params }) => {
        removed = params.participantUserId;
        return inChat([]);
      }),
    );
    const onUrlUpdate = vi.fn();
    renderDialog({ onUrlUpdate });
    const user = userEvent.setup();

    const people = await screen.findByRole("list", {
      name: "People in this chat",
    });
    // Only the person who started the chat takes others out.
    expect(
      within(people).queryByRole("button", { name: "Remove Alice Smith" }),
    ).toBeNull();
    await user.click(within(people).getByRole("button", { name: "Leave" }));

    await waitFor(() => expect(removed).toBe("bob"));
    await waitFor(() => expect(lastSessionId(onUrlUpdate)).toBeNull());
    expect(onUrlUpdate).toHaveBeenCalled();
  });

  it("shows the server's reason when someone can't be added", async () => {
    signIn("alice");
    const reason =
      "Everyone you add has to be a member of this chat's organization, and of its team if it has one.";
    server.use(
      getGetV2ListParticipantsMockHandler200(inChat([ALICE, BOB])),
      getGetV2ListOrganizationMembersMockHandler200(MEMBERS),
      http.post("*/api/chat/sessions/:sessionId/participants", () =>
        HttpResponse.json({ detail: reason }, { status: 422 }),
      ),
    );
    renderDialog();
    const user = userEvent.setup();

    await user.click(
      await screen.findByRole("checkbox", { name: "dan@example.com" }),
    );
    await user.click(screen.getByRole("button", { name: "Add to chat" }));

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Couldn't add them",
          description: reason,
          variant: "destructive",
        }),
      ),
    );
  });
});

describe("sharing a private chat that has messages", () => {
  function sharePrivateChat() {
    signIn("alice");
    const previews: URLSearchParams[] = [];
    const copied: unknown[] = [];
    server.use(
      getGetV2ListParticipantsMockHandler200(inChat([])),
      getGetV2ListOrganizationMembersMockHandler200(MEMBERS),
      getGetV2PreviewSharedCopyMockHandler200(
        ({ request }): SharedCopyPreview => {
          const query = new URL(request.url).searchParams;
          previews.push(query);
          if (query.get("history") === "none")
            return { message_count: 0, tools_used: {} };
          if (query.get("history") === "from_message")
            return { message_count: 1, tools_used: {} };
          return {
            message_count: 12,
            tools_used: { run_block: 1, web_search: 3, create_agent: 1 },
          };
        },
      ),
      getPostV2CreateSharedCopyMockHandler200(async ({ request }) => {
        copied.push(await request.json());
        return { session_id: "shared-chat" };
      }),
    );
    const onUrlUpdate = vi.fn();
    renderDialog({ messages: PRIVATE_HISTORY, onUrlUpdate });
    return { previews, copied, onUrlUpdate };
  }

  it("says what goes with it, then opens the new chat it makes", async () => {
    const { copied, onUrlUpdate } = sharePrivateChat();
    const user = userEvent.setup();

    expect(
      await screen.findByText("Only you can see this chat so far."),
    ).toBeDefined();
    expect(await screen.findByText("12 messages go with it.")).toBeDefined();
    expect(
      screen.getByText(
        "Results in them came from: Web search, Action, Workflow creation.",
      ),
    ).toBeDefined();

    await user.click(
      await screen.findByRole("checkbox", {
        name: "Carol Diaz, carol@example.com",
      }),
    );
    await user.click(
      screen.getByRole("button", { name: "Share as a new chat" }),
    );

    await waitFor(() =>
      expect(copied).toEqual([{ user_ids: ["carol"], history: "all" }]),
    );
    await waitFor(() => expect(lastSessionId(onUrlUpdate)).toBe("shared-chat"));
  });

  it("can start fresh, or from one of the messages people sent", async () => {
    const { previews, copied } = sharePrivateChat();
    const user = userEvent.setup();

    await user.click(await screen.findByRole("radio", { name: "Start fresh" }));
    expect(await screen.findByText("No messages go with it.")).toBeDefined();

    await user.click(screen.getByRole("radio", { name: "From a message" }));
    expect(
      screen.getByRole("button", { name: "Share as a new chat" }),
    ).toHaveProperty("disabled", true);
    fireEvent.click(screen.getByRole("combobox", { name: "Start from" }));
    fireEvent.click(
      await screen.findByRole("option", { name: "Now book the venue" }),
    );
    expect(await screen.findByText("1 message goes with it.")).toBeDefined();
    expect(previews.at(-1)?.get("from_sequence")).toBe("4");

    await user.click(
      screen.getByRole("checkbox", { name: "Carol Diaz, carol@example.com" }),
    );
    await user.click(
      screen.getByRole("button", { name: "Share as a new chat" }),
    );

    await waitFor(() =>
      expect(copied).toEqual([
        { user_ids: ["carol"], history: "from_message", from_sequence: 4 },
      ]),
    );
  });
});
