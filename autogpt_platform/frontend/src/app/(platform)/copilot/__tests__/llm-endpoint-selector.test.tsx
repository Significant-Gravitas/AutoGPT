import {
  getGetV2ListChatLlmEndpointsMockHandler200,
  getGetV2ListChatTransportsMockHandler,
  getPostV2CreateSessionMockHandler,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  assistantTextChunks,
  createStreamHold,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { focusManager } from "@tanstack/react-query";
import { act, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { forgetInterviewSessions } from "../components/ChatMessagesContainer/InterviewSurfaceContext";
import { resetCopilotChatRegistry } from "../copilotChatRegistry";
import { useLlmEndpointStore } from "../llmEndpointStore";
import { useCopilotUIStore } from "../store";
import {
  renderHost,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  typeAndSend,
} from "./sse-helpers";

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

const ENDPOINTS = [
  { id: "ollama", name: "Office Ollama", models: ["llama3.1:8b", "qwen2.5"] },
  { id: "vllm", name: "GPU box", models: ["mistral/7b"] },
];

beforeEach(() => {
  // A new chat is created in the active organization, so one must be loaded.
  useOrgTeamStore.setState({ activeOrgID: "org-1", isLoaded: true });
  server.use(
    http.get(/\/api\/proxy\/api\/home(?:\?.*)?$/, () =>
      HttpResponse.json(makeDashboard([])),
    ),
  );
});

afterEach(() => {
  resetCopilotChatRegistry();
  forgetInterviewSessions();
  useLlmEndpointStore.setState({ choices: {} });
  focusManager.setFocused(undefined);
});

describe("LLM endpoint selector", { timeout: 15_000 }, () => {
  it("is absent when no endpoint is configured, and the request names none", async () => {
    const bodies = captureStreamBodies();

    renderHost();
    await typeAndSend("hi");

    await waitFor(() => expect(bodies).toHaveLength(1));
    await openMoreOptions();
    expect(screen.queryByRole("button", { name: /model source/i })).toBeNull();
    expect(bodies[0]).not.toHaveProperty("llm_endpoint_id");
    expect(bodies[0]).not.toHaveProperty("llm_endpoint_model");
  });

  it("lists each endpoint with its models", async () => {
    useEndpoints();

    renderHost();
    await openPicker(/model source: default/i);

    expect(
      await screen.findByRole("menuitemradio", { name: "Default" }),
    ).toBeDefined();
    expect(screen.getByText("Office Ollama")).toBeDefined();
    expect(screen.getByText("GPU box")).toBeDefined();
    expect(
      screen.getByRole("menuitemradio", { name: "qwen2.5" }),
    ).toBeDefined();
    expect(
      screen.getByRole("menuitemradio", { name: "mistral/7b" }),
    ).toBeDefined();
  });

  it("sends the picked endpoint and model on the next request", async () => {
    useEndpoints();
    const bodies = captureStreamBodies();

    renderHost();
    await pickModel(/model source: default/i, "qwen2.5");

    expect(
      await findPickerButton(/model source: office ollama · qwen2\.5/i),
    ).toBeDefined();
    await typeAndSend("hi");

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).toMatchObject({
      llm_endpoint_id: "ollama",
      llm_endpoint_model: "qwen2.5",
    });
  });

  it("keeps a slash in the model name", async () => {
    useEndpoints();
    const bodies = captureStreamBodies();

    renderHost();
    await pickModel(/model source: default/i, "mistral/7b");
    await typeAndSend("hi");

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).toMatchObject({
      llm_endpoint_id: "vllm",
      llm_endpoint_model: "mistral/7b",
    });
  });

  it("shows what the chat saved, and sends nothing until the user changes it", async () => {
    useEndpoints();
    const bodies = captureStreamBodies();

    renderHost({
      sessionOverride: {
        metadata: {
          dry_run: false,
          llm_endpoint_id: "ollama",
          llm_endpoint_model: "llama3.1:8b",
        },
      },
    });

    expect(
      await findPickerButton(/model source: office ollama · llama3\.1:8b/i),
    ).toBeDefined();
    await typeAndSend("hi");

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).not.toHaveProperty("llm_endpoint_id");
    expect(bodies[0]).not.toHaveProperty("llm_endpoint_model");
  });

  it("sends explicit nulls when the user goes back to Default", async () => {
    useEndpoints();
    const bodies = captureStreamBodies();

    renderHost({
      sessionOverride: {
        metadata: {
          dry_run: false,
          llm_endpoint_id: "ollama",
          llm_endpoint_model: "qwen2.5",
        },
      },
    });
    const user = userEvent.setup();
    await user.click(await findPickerButton(/model source: office ollama/i));
    await user.click(
      await screen.findByRole("menuitemradio", { name: "Default" }),
    );
    await typeAndSend("hi");

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).toMatchObject({
      llm_endpoint_id: null,
      llm_endpoint_model: null,
    });
  });

  it("carries a new chat's pick into the first request of the session it creates", async () => {
    useEndpoints();
    const bodies = captureStreamBodies();
    server.use(
      getGetV2ListChatTransportsMockHandler({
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
      getPostV2CreateSessionMockHandler({
        id: TEST_SESSION_ID,
        created_at: "2026-05-13T00:00:00Z",
        user_id: "test-user",
      }),
    );

    renderHost({ searchParams: "" });
    await pickModel(/model source: default/i, "qwen2.5");
    await typeAndSend("hi");

    await waitFor(() => expect(bodies).toHaveLength(1), { timeout: 5000 });
    expect(bodies[0]).toMatchObject({
      llm_endpoint_id: "ollama",
      llm_endpoint_model: "qwen2.5",
    });
  });

  it("keeps Default available once every endpoint is removed, for a chat still set to one", async () => {
    server.use(getGetV2ListChatLlmEndpointsMockHandler200({ endpoints: [] }));
    const bodies = captureStreamBodies();

    renderHost({
      sessionOverride: {
        metadata: {
          dry_run: false,
          llm_endpoint_id: "ollama",
          llm_endpoint_model: "qwen2.5",
        },
      },
    });
    const user = userEvent.setup();
    await user.click(await findPickerButton(/model source: ollama/i));
    await user.click(
      await screen.findByRole("menuitemradio", { name: "Default" }),
    );
    await typeAndSend("hi");

    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).toMatchObject({
      llm_endpoint_id: null,
      llm_endpoint_model: null,
    });
  });

  it("stays hidden with no endpoints for a chat that never had one", async () => {
    server.use(getGetV2ListChatLlmEndpointsMockHandler200({ endpoints: [] }));

    renderHost();
    await waitFor(() =>
      expect(screen.getByLabelText(/chat message input/i)).toHaveProperty(
        "disabled",
        false,
      ),
    );

    await openMoreOptions();
    expect(screen.queryByRole("button", { name: /model source/i })).toBeNull();
  });

  it("cannot be changed while a turn is running", async () => {
    useEndpoints();
    const { hold, release } = createStreamHold(1);
    server.use(
      http.post(
        `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}/stream`,
        async ({ request }) =>
          streamSseResponse(assistantTextChunks("Done."), {
            abortSignal: request.signal,
            hold,
          }),
      ),
    );

    renderHost();
    await typeAndSend("hi");

    try {
      const button = await findPickerButton(/model source: default/i);
      await waitFor(() =>
        expect((button as HTMLButtonElement).disabled).toBe(true),
      );
    } finally {
      release();
    }
    await waitFor(async () =>
      expect(
        (
          (await findPickerButton(
            /model source: default/i,
          )) as HTMLButtonElement
        ).disabled,
      ).toBe(false),
    );
  });

  it("is hidden on a new chat that starts on a linked account", async () => {
    useEndpoints();
    server.use(
      getGetV2ListChatTransportsMockHandler({
        transports: [
          {
            auth_provider: "codex",
            credential_id: "cred-1",
            label: "ChatGPT",
            available: true,
            default: true,
          },
        ],
      }),
    );

    renderHost({ searchParams: "" });
    await waitFor(() =>
      expect(screen.getByLabelText(/chat message input/i)).toHaveProperty(
        "disabled",
        false,
      ),
    );

    await openMoreOptions();
    expect(screen.queryByRole("button", { name: /model source/i })).toBeNull();
  });

  it("drops a staged pick when the new chat moves to a linked account", async () => {
    useEndpoints();
    const bodies = captureStreamBodies();
    server.use(
      getGetV2ListChatTransportsMockHandler({
        transports: [
          {
            auth_provider: "platform",
            credential_id: null,
            label: "AutoGPT Platform",
            available: true,
            default: true,
          },
          {
            auth_provider: "codex",
            credential_id: "cred-1",
            label: "ChatGPT",
            available: true,
            default: false,
          },
        ],
      }),
      getPostV2CreateSessionMockHandler({
        id: TEST_SESSION_ID,
        created_at: "2026-05-13T00:00:00Z",
        user_id: "test-user",
      }),
    );

    renderHost({ searchParams: "" });
    await pickModel(/model source: default/i, "qwen2.5");
    act(() => {
      useCopilotUIStore
        .getState()
        .setCopilotLlmAuth({ authProvider: "codex", credentialId: "cred-1" });
    });
    await waitFor(() =>
      expect(useLlmEndpointStore.getState().choices).toEqual({}),
    );
    await typeAndSend("hi");

    await waitFor(() => expect(bodies).toHaveLength(1), { timeout: 5000 });
    expect(bodies[0]).not.toHaveProperty("llm_endpoint_id");
  });

  it("is hidden on a chat with a team's expert, which keeps the platform's model", async () => {
    useEndpoints();

    renderHost({
      sessionOverride: { metadata: { dry_run: false, team_expert: true } },
    });
    await waitFor(() =>
      expect(screen.getByLabelText(/chat message input/i)).toHaveProperty(
        "disabled",
        false,
      ),
    );

    await openMoreOptions();
    expect(screen.queryByRole("button", { name: /model source/i })).toBeNull();
  });

  it("hides endpoint picks on an onboarding interview", async () => {
    useEndpoints();

    renderHost({
      sessionOverride: {
        metadata: {
          dry_run: false,
          kind: "onboarding_interview",
        },
      },
    });
    await waitFor(() =>
      expect(screen.getByLabelText(/chat message input/i)).toHaveProperty(
        "disabled",
        false,
      ),
    );

    await openMoreOptions();
    expect(screen.queryByRole("button", { name: /model source/i })).toBeNull();
  });

  it("keeps Default on an interview that already has an endpoint", async () => {
    useEndpoints();

    renderHost({
      sessionOverride: {
        metadata: {
          dry_run: false,
          kind: "onboarding_interview",
          llm_endpoint_id: "ollama",
          llm_endpoint_model: "qwen2.5",
        },
      },
    });
    const user = userEvent.setup();
    await user.click(await findPickerButton(/model source: office ollama/i));
    expect(
      await screen.findByRole("menuitemradio", { name: "Default" }),
    ).toBeDefined();
    expect(screen.queryByRole("menuitemradio", { name: "qwen2.5" })).toBeNull();
  });

  it("is shown on a Local PC chat, where the backend translates", async () => {
    useEndpoints();

    renderHost({
      sessionOverride: {
        metadata: {
          dry_run: false,
          execution_target: {
            kind: "local",
            machine_id: "m1",
            allowed_root: "/work",
            revision: 1,
          },
        },
      },
    });
    await waitFor(() =>
      expect(screen.getByLabelText(/chat message input/i)).toHaveProperty(
        "disabled",
        false,
      ),
    );

    expect(await findPickerButton(/model source: default/i)).toBeDefined();
  });
});

describe("llmEndpointStore", () => {
  it("carries a new chat's pick over to the session its first send creates", () => {
    const store = useLlmEndpointStore.getState();
    store.choose(null, { endpointId: "ollama", model: "qwen2.5" });
    store.bindNewChatToSession("created-1");

    expect(useLlmEndpointStore.getState().choices).toEqual({
      "created-1": { endpointId: "ollama", model: "qwen2.5" },
    });
  });

  it("discarding a chat's pick leaves the others alone", () => {
    const store = useLlmEndpointStore.getState();
    store.choose(null, { endpointId: "ollama", model: "qwen2.5" });
    store.choose("session-1", { endpointId: "vllm", model: "mistral/7b" });
    store.discard("session-1");

    expect(useLlmEndpointStore.getState().choices).toEqual({
      "": { endpointId: "ollama", model: "qwen2.5" },
    });
  });

  it("clearing the new chat pick leaves session picks alone", () => {
    const store = useLlmEndpointStore.getState();
    store.choose(null, { endpointId: "ollama", model: "qwen2.5" });
    store.choose("session-1", { endpointId: null, model: null });
    store.clearNewChatChoice();

    expect(useLlmEndpointStore.getState().choices).toEqual({
      "session-1": { endpointId: null, model: null },
    });
  });
});

function useEndpoints() {
  server.use(
    getGetV2ListChatLlmEndpointsMockHandler200({ endpoints: ENDPOINTS }),
  );
}

function captureStreamBodies() {
  const bodies: Record<string, unknown>[] = [];
  server.use(
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}/stream`,
      async ({ request }) => {
        bodies.push((await request.json()) as Record<string, unknown>);
        return streamSseResponse(assistantTextChunks("Done."), {
          abortSignal: request.signal,
        });
      },
    ),
  );
  return bodies;
}

// The picker lives behind the composer's "..." menu, and the panel closes
// again once a pick is made: open it only when it is not showing.
async function openMoreOptions() {
  if (screen.queryByRole("button", { name: /model source/i })) return;
  // The overflow menu is omitted when nothing inside it is showing. A
  // selector that rendered would put "More options" on the composer.
  const more = screen.queryByRole("button", { name: /more options/i });
  if (!more) return;
  const user = userEvent.setup();
  await user.click(more);
}

async function findPickerButton(name: RegExp) {
  if (!screen.queryByRole("button", { name: /model source/i })) {
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: /more options/i }),
    );
  }
  return screen.findByRole("button", { name });
}

async function openPicker(trigger: RegExp) {
  const user = userEvent.setup();
  await user.click(await findPickerButton(trigger));
}

async function pickModel(trigger: RegExp, model: string) {
  await openPicker(trigger);
  const user = userEvent.setup();
  await user.click(await screen.findByRole("menuitemradio", { name: model }));
}
