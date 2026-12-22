import {
  getGetV2GetSessionMockHandler200,
  getGetV2ListChatTransportsMockHandler200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetHomeDashboardMockHandler200,
  getGetHomeDashboardResponseMock200,
} from "@/app/api/__generated__/endpoints/home/home.msw";
import type { CreateSessionRequest } from "@/app/api/__generated__/models/createSessionRequest";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { server } from "@/mocks/mock-server";
import {
  assistantTextChunks,
  createStreamHold,
  streamSseResponse,
  type StreamHold,
} from "@/tests/integrations/copilot-sse";
import { act, renderHook, screen, waitFor } from "@testing-library/react";
import { withNuqsTestingAdapter } from "nuqs/adapters/testing";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useAutoRoutedChip } from "../components/AutoRoutedChip/useAutoRoutedChip";
import { useCopilotUIStore } from "../store";
import {
  renderHost,
  resetChatRuntimes,
  SessionKeyedHost,
  TEST_BACKEND_BASE_URL,
  typeAndSend,
} from "./sse-helpers";

// Automatic routing: the first message of a new chat with Otto rides along on
// the create, the server opens the chat with the expert it belongs to, and
// the chat says where it went, with a way back to Otto.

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

const MESSAGE = "Draft this week's newsletter";
const EXPERT_CHAT = "routed-to-maria";
const OTTO_CHAT = "kept-with-otto";

const maria: Expert = {
  id: "expert-maria",
  name: "Maria",
  avatar_url: null,
  role: "Marketing Strategist",
  bio: null,
  skills: [],
  tagline: null,
  identity: "",
  voice_preferences: "",
  boundaries: "",
  protected_soul_rules: [],
  is_template: false,
  source_template_id: null,
  is_archived: false,
  workflows: [],
};

interface Backend {
  creates: CreateSessionRequest[];
  /** Messages each chat's stream was sent, by chat. */
  sends: Record<string, string[]>;
  /** Chats whose running turn the user stopped. */
  cancels: string[];
  /** The person's switch, and every change sent to it. */
  routing: { available: boolean; enabled: boolean };
  switches: boolean[];
}

/** A server that routes a create to Maria when asked to judge it, and opens
 *  a plain chat with Otto otherwise, and renders the chat host on it. */
function renderOnRoutingBackend({
  holdExpertReply,
  openAt,
  hasMoreMessages = false,
  isRoutingAvailable = true,
}: {
  holdExpertReply?: StreamHold;
  /** Open an existing routed chat at this URL instead of a new chat. */
  openAt?: string;
  hasMoreMessages?: boolean;
  isRoutingAvailable?: boolean;
} = {}): Backend {
  const backend: Backend = {
    creates: [],
    sends: openAt ? { [EXPERT_CHAT]: [MESSAGE] } : {},
    cancels: [],
    routing: { available: isRoutingAvailable, enabled: isRoutingAvailable },
    switches: [],
  };
  const autoRouted = (id: string) => id === EXPERT_CHAT;
  server.use(
    getGetV2ListChatTransportsMockHandler200({
      transports: [
        {
          auth_provider: "platform",
          credential_id: null,
          label: "AutoGPT Platform",
          available: true,
          default: true,
        },
      ],
    }),
    getListExpertIdentitiesMockHandler([maria]),
    http.get("*/api/chat/auto-routing", () =>
      HttpResponse.json(backend.routing),
    ),
    http.put("*/api/chat/auto-routing", async ({ request }) => {
      const { enabled } = (await request.json()) as { enabled: boolean };
      backend.switches.push(enabled);
      backend.routing = { ...backend.routing, enabled };
      return HttpResponse.json(backend.routing);
    }),
    // The new chat's empty state reads Home; nothing on it is under test.
    getGetHomeDashboardMockHandler200(
      getGetHomeDashboardResponseMock200({
        timezone: "UTC",
        attention: [],
        active_tasks: [],
        upcoming_tasks: [],
        agents: [],
      }),
    ),
    http.post("*/api/chat/sessions", async ({ request }) => {
      const body = (await request.json()) as CreateSessionRequest;
      backend.creates.push(body);
      const id = body.route_message ? EXPERT_CHAT : OTTO_CHAT;
      return HttpResponse.json({
        id,
        created_at: "2026-12-03T00:00:00Z",
        user_id: "test-user",
        expert_id: autoRouted(id) ? maria.id : null,
        metadata: { dry_run: false, auto_routed: autoRouted(id) },
      });
    }),
  );
  const sessionResponse = getGetV2GetSessionMockHandler200(({ params }) => {
    const id = String(params.sessionId);
    return {
      id,
      created_at: "2026-12-03T00:00:00Z",
      updated_at: "2026-12-03T00:00:00Z",
      user_id: "test-user",
      chat_status: "idle",
      messages: (backend.sends[id] ?? []).map((content, sequence) => ({
        role: "user",
        content,
        sequence,
      })),
      has_more_messages: autoRouted(id) && hasMoreMessages,
      oldest_sequence: null,
      active_stream: null,
      metadata: { dry_run: false, auto_routed: autoRouted(id) },
      expert_id: autoRouted(id) ? maria.id : null,
      background_pending: false,
    };
  });
  if (openAt) {
    renderHost({
      ui: <SessionKeyedHost />,
      searchParams: openAt,
      rememberUrl: true,
      sessionResponse,
    });
  } else {
    renderHost({ newChat: true, sessionResponse });
  }
  server.use(
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/chat/sessions/:sessionId/stream`,
      async ({ request, params }) => {
        const id = String(params.sessionId);
        const { message = "" } = (await request.json()) as {
          message?: string;
        };
        backend.sends[id] = [...(backend.sends[id] ?? []), message];
        return streamSseResponse(
          assistantTextChunks(`Reply in ${id}.`, {
            messageId: `reply-${id}`,
            textPartId: `reply-${id}-text`,
          }),
          {
            abortSignal: request.signal,
            hold: id === EXPERT_CHAT ? holdExpertReply : undefined,
          },
        );
      },
    ),
    http.post("*/api/chat/sessions/:sessionId/cancel", ({ params }) => {
      backend.cancels.push(String(params.sessionId));
      return HttpResponse.json({ cancelled: true, reason: null });
    }),
  );
  return backend;
}

beforeEach(() => {
  resetChatRuntimes();
  sessionStorage.clear();
});

afterEach(() => {
  resetChatRuntimes();
  server.resetHandlers();
  sessionStorage.clear();
  useCopilotUIStore.setState({
    keepWithOttoMessage: null,
  });
});

describe("automatic routing from a new chat with Otto", () => {
  it("sends the first message for routing and says where the chat went", async () => {
    const backend = renderOnRoutingBackend();

    await typeAndSend(MESSAGE);

    await waitFor(() => expect(backend.sends[EXPERT_CHAT]).toEqual([MESSAGE]));
    expect(backend.creates[0].route_message).toBe(MESSAGE);
    expect(backend.creates[0].expert_id).toBeUndefined();
    expect(
      await screen.findByText("Otto sent this to Maria", undefined, {
        timeout: 5000,
      }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Keep it with Otto" }));
  });

  it("keeps it with Otto in one tap, in a new chat that is not routed again", async () => {
    const backend = renderOnRoutingBackend();
    await typeAndSend(MESSAGE);
    await screen.findByText("Reply in routed-to-maria.", undefined, {
      timeout: 5000,
    });

    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Keep it with Otto" }));

    await waitFor(() => expect(backend.sends[OTTO_CHAT]).toEqual([MESSAGE]), {
      timeout: 5000,
    });
    expect(backend.creates).toHaveLength(2);
    expect(backend.creates[1].route_message).toBeUndefined();
    expect(backend.creates[1].expert_id).toBeUndefined();
    await screen.findByText("Reply in kept-with-otto.", undefined, {
      timeout: 5000,
    });
    expect(screen.queryByTestId("auto-routed-chip")).toBeNull();
    // Nothing waits to be moved any more.
    expect(useCopilotUIStore.getState().keepWithOttoMessage).toBeNull();
  });

  it("stops the expert's reply when the user keeps it with Otto mid-turn", async () => {
    const { hold, release } = createStreamHold(2);
    try {
      const backend = renderOnRoutingBackend({ holdExpertReply: hold });
      await typeAndSend(MESSAGE);
      await waitFor(() =>
        expect(backend.sends[EXPERT_CHAT]).toEqual([MESSAGE]),
      );

      await userEvent
        .setup()
        .click(
          await screen.findByRole("button", { name: "Keep it with Otto" }),
        );

      await waitFor(() => expect(backend.sends[OTTO_CHAT]).toEqual([MESSAGE]), {
        timeout: 5000,
      });
      expect(backend.cancels).toEqual([EXPERT_CHAT]);
    } finally {
      release();
    }
  });

  it("turns automatic routing off from the chat, and back on", async () => {
    const backend = renderOnRoutingBackend();
    await typeAndSend(MESSAGE);
    const user = userEvent.setup();

    await user.click(
      await screen.findByRole("button", {
        name: "Turn off automatic routing",
      }),
    );
    await user.click(
      await screen.findByRole("button", {
        name: "Turn automatic routing back on",
      }),
    );

    await screen.findByRole("button", { name: "Turn off automatic routing" });
    expect(backend.switches).toEqual([false, true]);
  });

  it("offers no switch while automatic routing is not available", async () => {
    renderOnRoutingBackend({ isRoutingAvailable: false });
    await typeAndSend(MESSAGE);

    await screen.findByRole("button", { name: "Keep it with Otto" });
    expect(
      screen.queryByRole("button", { name: "Turn off automatic routing" }),
    ).toBeNull();
  });

  it("offers no way back while older messages are not loaded", async () => {
    renderOnRoutingBackend({
      openAt: `?sessionId=${EXPERT_CHAT}`,
      hasMoreMessages: true,
    });

    expect(
      await screen.findByText("Otto sent this to Maria", undefined, {
        timeout: 5000,
      }),
    ).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Keep it with Otto" }),
    ).toBeNull();
  });

  it("offers no way back once the user has carried on with the expert", async () => {
    const backend = renderOnRoutingBackend();
    await typeAndSend(MESSAGE);
    await screen.findByText("Reply in routed-to-maria.", undefined, {
      timeout: 5000,
    });

    await typeAndSend("Make it shorter");

    await waitFor(() =>
      expect(backend.sends[EXPERT_CHAT]).toEqual([MESSAGE, "Make it shorter"]),
    );
    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: "Keep it with Otto" }),
      ).toBeNull(),
    );
    expect(screen.getByText("Otto sent this to Maria")).toBeDefined();
  });
});

describe("Keep it with Otto from a routed chat opened through the expert's link", () => {
  it("leaves the expert's id behind, so the new chat is Otto's", async () => {
    const urls: string[] = [];
    const onStop = vi.fn(async () => null);
    const { result } = renderHook(
      () =>
        useAutoRoutedChip({
          messages: [
            {
              id: "opening",
              role: "user",
              parts: [{ type: "text", text: MESSAGE }],
            },
          ],
          hasMoreMessages: false,
          isExpertWorking: false,
          onStop,
        }),
      {
        wrapper: withNuqsTestingAdapter({
          searchParams: `?sessionId=${EXPERT_CHAT}&expertId=${maria.id}`,
          onUrlUpdate: ({ queryString }) => urls.push(queryString),
        }),
      },
    );

    await act(() => result.current.keepWithOtto());

    await waitFor(() => expect(urls.at(-1)).toBe(""));
    expect(useCopilotUIStore.getState().keepWithOttoMessage).toBe(MESSAGE);
    expect(onStop).not.toHaveBeenCalled();
  });
});
