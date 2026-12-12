import {
  getGetV2ListChatTransportsMockHandler200,
  getPostV2CreateSessionResponseMock200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  assistantTextChunks,
  copilotStreamHandler,
} from "@/tests/integrations/copilot-sse";
import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import {
  renderHost,
  resetChatRuntimes,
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

vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) => flag === actual.Flag.SHOW_ORG_SETTINGS,
    useFlagStatus: (flag: string) => ({
      enabled: flag === actual.Flag.SHOW_ORG_SETTINGS,
      ready: true,
      answered: true,
    }),
  };
});

function team(id: string, name: string, isDefault = false) {
  return {
    id,
    name,
    slug: name.toLowerCase(),
    isDefault,
    joinPolicy: "OPEN",
    orgId: "org-1",
  };
}

beforeEach(() => {
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.setState({ initialPrompt: null });
  window.localStorage.clear();
  // A team organization where the person is in Default and Research.
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [
      {
        id: "org-1",
        name: "Acme",
        slug: "acme",
        avatarUrl: null,
        isPersonal: false,
        memberCount: 3,
      },
    ],
    teams: [team("team-home", "Default", true), team("team-b", "Research")],
    isLoaded: true,
  });
  server.use(
    http.get(/\/api\/proxy\/api\/home(?:\?.*)?$/, () =>
      HttpResponse.json(makeDashboard([])),
    ),
  );
});

afterEach(() => {
  cleanup();
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.setState({ initialPrompt: null });
});

describe("Otto's new chat", { timeout: 15_000 }, () => {
  it("creates the chat in the team picked for it", async () => {
    const scopes: { org: string | null; team: string | null }[] = [];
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
      http.post("*/api/chat/sessions", ({ request }) => {
        scopes.push({
          org: request.headers.get("X-Org-Id"),
          team: request.headers.get("X-Team-Id"),
        });
        return HttpResponse.json(
          getPostV2CreateSessionResponseMock200({ id: TEST_SESSION_ID }),
        );
      }),
      copilotStreamHandler({
        baseUrl: TEST_BACKEND_BASE_URL,
        sessionId: TEST_SESSION_ID,
        chunks: assistantTextChunks("On it."),
      }),
    );

    renderHost({ newChat: true });
    fireEvent.click(await screen.findByRole("combobox", { name: "Team" }));
    fireEvent.click(await screen.findByRole("option", { name: "Research" }));
    await typeAndSend("plan the launch");

    await waitFor(() =>
      expect(scopes).toEqual([{ org: "org-1", team: "team-b" }]),
    );
  });
});
