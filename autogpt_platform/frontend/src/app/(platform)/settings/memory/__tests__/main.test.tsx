import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import { useOrgTeamStore } from "@/services/org-team/store";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { resetCopilotChatRegistry } from "@/app/(platform)/copilot/copilotChatRegistry";
import { TEST_BACKEND_BASE_URL } from "@/app/(platform)/copilot/__tests__/sse-helpers";
import {
  getListExpertsMockHandler200,
  getListExpertsResponseMock200,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetV2GetSessionMockHandler200,
  getGetV2GetSessionResponseMock200,
  getPostV2CreateSessionMockHandler200,
  getPostV2CreateSessionResponseMock200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getEraseMyMemoryMockHandler200,
  getForgetMyMemoryFactMockHandler200,
  getGetMyExpertMemoryOverviewMockHandler200,
  getGetMyMemoryOverviewMockHandler200,
  getListMyExpertMemoryFactsMockHandler200,
  getListMyMemoryFactsMockHandler200,
} from "@/app/api/__generated__/endpoints/memory/memory.msw";
import { server } from "@/mocks/mock-server";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";

// The CoPilot stream transport talks to the backend host directly (it
// bypasses the Next proxy), so MSW must match an absolute URL.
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

vi.mock("@/app/(platform)/copilot/helpers", async (importActual) => {
  const actual =
    await importActual<typeof import("@/app/(platform)/copilot/helpers")>();
  return {
    ...actual,
    getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
  };
});

vi.mock("@/services/feature-flags/use-get-flag", () => ({
  Flag: {
    DREAM_SKILL_LEARNING_ENABLED: "dream-skill-learning-enabled",
    CHAT_MODE_OPTION: "chat-mode-option",
  },
  useGetFlag: () => false,
  useFlagStatus: () => ({
    enabled: false,
    answered: true,
  }),
}));

import SettingsMemoryPage from "../page";

const SESSION_ID = "memory-chat-session-1";

const FACTS = {
  expert_id: null,
  items: [
    {
      uuid: "edge-1",
      fact: "Runs a DTC candle brand called Emberline",
      name: "runs",
      source: "User",
      target: "Emberline",
      created_at: "2026-08-16T00:00:00Z",
    },
    {
      uuid: "edge-2",
      fact: "Prefers weekly summary emails on Monday mornings",
      name: "prefers",
      source: "User",
      target: "Monday summaries",
      created_at: "2026-08-14T00:00:00Z",
    },
  ],
};

function mockHappyPath() {
  server.use(
    getListExpertsMockHandler200([]),
    getListMyMemoryFactsMockHandler200(FACTS),
    getGetMyMemoryOverviewMockHandler200({
      expert_id: null,
      facts: 214,
      entities: 90,
      episodes: 41,
    }),
  );
}

beforeEach(() => {
  resetCopilotChatRegistry();
  window.history.replaceState({}, "", "/settings/memory");
});

describe("Settings memory page", () => {
  it("isolates memory cache and pending responses when switching organizations", async () => {
    mockHappyPath();
    let releaseOld!: () => void;
    const oldResponse = new Promise<void>((resolve) => {
      releaseOld = resolve;
    });
    const seen: string[] = [];
    server.use(
      getListMyMemoryFactsMockHandler200(async ({ request }) => {
        const org = request.headers.get("X-Org-Id") ?? "missing";
        seen.push(org);
        if (org === "org-a") await oldResponse;
        return {
          expert_id: null,
          items: [{ ...FACTS.items[0], fact: `${org} private business` }],
        };
      }),
    );
    useOrgTeamStore.setState({ activeOrgID: "org-a", isLoaded: true });
    render(<SettingsMemoryPage />);
    await waitFor(() => expect(seen).toContain("org-a"));
    act(() => useOrgTeamStore.setState({ activeOrgID: "org-b" }));
    expect(await screen.findByText("org-b private business")).toBeDefined();
    await act(async () => {
      releaseOld();
      await oldResponse;
    });
    expect(screen.queryByText("org-a private business")).toBeNull();
    act(() => useOrgTeamStore.setState({ activeOrgID: "org-a" }));
    expect(await screen.findByText("org-a private business")).toBeDefined();
    expect(screen.queryByText("org-b private business")).toBeNull();
  });

  it("renders recent memories for the Otto scope", async () => {
    mockHappyPath();
    render(<SettingsMemoryPage />);

    expect(
      await screen.findByText("Runs a DTC candle brand called Emberline"),
    ).toBeDefined();
    expect(
      screen.getByText("Prefers weekly summary emails on Monday mornings"),
    ).toBeDefined();
    expect(screen.getByRole("heading", { name: "Memory" })).toBeDefined();
    expect(
      screen.getByRole("button", { name: "View my summary" }),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Forget a topic…" }),
    ).toBeDefined();
  });

  it("shows the empty state when nothing is remembered yet", async () => {
    server.use(
      getListExpertsMockHandler200([]),
      getListMyMemoryFactsMockHandler200({ expert_id: null, items: [] }),
      getGetMyMemoryOverviewMockHandler200({
        expert_id: null,
        facts: 0,
        entities: 0,
        episodes: 0,
      }),
    );
    render(<SettingsMemoryPage />);

    expect(await screen.findByText(/Nothing remembered yet/)).toBeDefined();
  });

  it("forgets the memory its Forget button names", async () => {
    mockHappyPath();
    const forgotten: string[] = [];
    server.use(
      getForgetMyMemoryFactMockHandler200((info) => {
        forgotten.push(String(info.params.factUuid));
        return { uuid: String(info.params.factUuid), forgotten: true };
      }),
    );
    render(<SettingsMemoryPage />);

    await screen.findByText("Runs a DTC candle brand called Emberline");
    const user = userEvent.setup();
    await user.click(
      screen.getByRole("button", {
        name: 'Forget "Prefers weekly summary emails on Monday mornings"',
      }),
    );

    await waitFor(() => expect(forgotten).toEqual(["edge-2"]));
  });

  it("names a memory with no text by the two things it connects", async () => {
    mockHappyPath();
    server.use(
      getListMyMemoryFactsMockHandler200({
        expert_id: null,
        items: [{ ...FACTS.items[0], fact: "" }],
      }),
    );
    render(<SettingsMemoryPage />);

    expect(await screen.findByText("User → Emberline")).toBeDefined();
    expect(
      screen.getByRole("button", { name: 'Forget "User → Emberline"' }),
    ).toBeDefined();
  });

  it("gates the scope erase behind typed confirmation", async () => {
    mockHappyPath();
    let erased = false;
    server.use(
      getEraseMyMemoryMockHandler200(() => {
        erased = true;
        return { expert_id: null, deleted_nodes: 214, erased: true };
      }),
    );
    render(<SettingsMemoryPage />);

    await screen.findByText("Runs a DTC candle brand called Emberline");
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Erase memory" }));

    const confirm = await screen.findByRole("button", {
      name: "Erase everything",
    });
    expect(confirm.hasAttribute("disabled")).toBe(true);
    expect(screen.getByText(/214 memories/)).toBeDefined();

    await user.type(screen.getByPlaceholderText("Otto"), "Otto");
    await waitFor(() => expect(confirm.hasAttribute("disabled")).toBe(false));

    await user.click(confirm);
    await waitFor(() => expect(erased).toBe(true));
  });

  it("switches scope to an expert through the scope selector", async () => {
    const maria = {
      ...getListExpertsResponseMock200()[0],
      id: "expert-maria",
      name: "Maria",
      role: "Growth Marketer",
      avatar_url: null,
      is_archived: false,
    };
    const expertFactRequests: string[] = [];
    server.use(
      getListExpertsMockHandler200([maria]),
      getListMyMemoryFactsMockHandler200(FACTS),
      getGetMyMemoryOverviewMockHandler200({
        expert_id: null,
        facts: 214,
        entities: 90,
        episodes: 41,
      }),
      getListMyExpertMemoryFactsMockHandler200((info) => {
        expertFactRequests.push(String(info.params.expertId));
        return {
          expert_id: "expert-maria",
          items: [
            {
              uuid: "edge-m1",
              fact: "Q4 campaign brief is due Friday",
              name: "due",
              source: "Campaign",
              target: "Friday",
              created_at: "2026-08-17T00:00:00Z",
            },
          ],
        };
      }),
      getGetMyExpertMemoryOverviewMockHandler200({
        expert_id: "expert-maria",
        facts: 12,
        entities: 8,
        episodes: 3,
      }),
    );
    render(<SettingsMemoryPage />);

    await screen.findByText("Runs a DTC candle brand called Emberline");
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Memory scope" }));
    await user.click(
      await screen.findByRole("menuitem", { name: /Growth Marketer/ }),
    );

    expect(
      await screen.findByText("Q4 campaign brief is due Friday"),
    ).toBeDefined();
    expect(expertFactRequests).toEqual(["expert-maria"]);
    expect(
      screen.getByRole("button", { name: "View Maria's summary" }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Erase memory" })).toBeDefined();
    expect(screen.getByText(/Erase Maria's memory/)).toBeDefined();
  });

  it("opens on an expert's scope when linked with ?expert=", async () => {
    const maria = {
      ...getListExpertsResponseMock200()[0],
      id: "expert-maria",
      name: "Maria",
      role: "Growth Marketer",
      avatar_url: null,
      is_archived: false,
    };
    const expertFactRequests: string[] = [];
    server.use(
      getListExpertsMockHandler200([maria]),
      getListMyMemoryFactsMockHandler200(FACTS),
      getGetMyExpertMemoryOverviewMockHandler200({
        expert_id: "expert-maria",
        facts: 12,
        entities: 8,
        episodes: 3,
      }),
      getListMyExpertMemoryFactsMockHandler200((info) => {
        expertFactRequests.push(String(info.params.expertId));
        return {
          expert_id: "expert-maria",
          items: [
            {
              uuid: "edge-m1",
              fact: "Q4 campaign brief is due Friday",
              name: "due",
              source: "Campaign",
              target: "Friday",
              created_at: "2026-08-17T00:00:00Z",
            },
          ],
        };
      }),
    );
    window.history.replaceState({}, "", "/settings/memory?expert=expert-maria");

    render(<SettingsMemoryPage />);

    expect(
      await screen.findByText("Q4 campaign brief is due Friday"),
    ).toBeDefined();
    expect(expertFactRequests).toEqual(["expert-maria"]);
    expect(screen.getByText(/Erase Maria's memory/)).toBeDefined();
  });

  it.each([
    ["an expert the caller no longer has", "expert-gone"],
    ["an empty value", ""],
  ])(
    "falls back to AutoPilot when ?expert= is %s",
    async (_case, expertParam) => {
      mockHappyPath();
      server.use(
        http.get(
          /\/api\/proxy\/api\/memory\/experts\/expert-gone\/(?:facts|overview)/,
          () =>
            HttpResponse.json({ detail: "Expert not found" }, { status: 404 }),
        ),
      );
      window.history.replaceState(
        {},
        "",
        `/settings/memory?expert=${expertParam}`,
      );

      render(<SettingsMemoryPage />);

      expect(
        await screen.findByText("Runs a DTC candle brand called Emberline"),
      ).toBeDefined();
      expect(
        screen.getByRole("button", { name: "View my summary" }),
      ).toBeDefined();
    },
  );

  it("opens the summary chat in-pane and auto-sends the seeded prompt", async () => {
    mockHappyPath();
    const createBodies: unknown[] = [];
    const streamBodies: string[] = [];
    server.use(
      getPostV2CreateSessionMockHandler200(async (info) => {
        createBodies.push(await info.request.clone().json());
        return getPostV2CreateSessionResponseMock200({ id: SESSION_ID });
      }),
      getGetV2GetSessionMockHandler200(
        getGetV2GetSessionResponseMock200({
          id: SESSION_ID,
          messages: [],
          active_stream: null,
        }),
      ),
      http.post(
        `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${SESSION_ID}/stream`,
        async ({ request }) => {
          streamBodies.push(await request.clone().text());
          return streamSseResponse(
            assistantTextChunks("Here's what I know about you."),
            { abortSignal: request.signal },
          );
        },
      ),
    );
    render(<SettingsMemoryPage />);

    await screen.findByText("Runs a DTC candle brand called Emberline");
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "View my summary" }));

    expect(await screen.findByText("Otto's memory")).toBeDefined();
    await waitFor(() => expect(createBodies.length).toBe(1));
    await waitFor(() => expect(streamBodies.length).toBe(1));
    expect(streamBodies[0]).toContain(
      "Give me a summary of everything you know about me",
    );
    expect(
      await screen.findByText("Here's what I know about you."),
    ).toBeDefined();
  });
});
