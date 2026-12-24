import {
  getGetV2GetCopilotUsageMockHandler,
  getGetV2ListChatConnectionsMockHandler,
  getGetV2ListChatTransportsMockHandler,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetV1ListCredentialsMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import type { CoPilotUsagePublic } from "@/app/api/__generated__/models/coPilotUsagePublic";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { ORG_HEADER_NAME } from "@/services/org-team/header-names";
import { useOrgTeamStore } from "@/services/org-team/store";
import { setTrialUser } from "@/tests/integrations/trial-fixtures";
import { act, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resetCopilotChatRegistry } from "../copilotChatRegistry";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import { budgetHandlers, connection, renderChat } from "./budget-helpers";
import { TEST_BACKEND_BASE_URL } from "./sse-helpers";

// The chat asks for its organization's transports, AI connections and
// credentials once the workspace has opened, and in it. Asked before, each
// would be asked again when the workspace opens, and the first request
// dropped, at times after its answer had started.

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
    user: { id: "test-user" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));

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

vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({ isPaymentEnabled: true, isResolved: true }),
}));

const PERSONAL_ORG = {
  id: "org-personal",
  name: "Personal",
  slug: "personal",
  avatarUrl: null,
  isPersonal: true,
  memberCount: 1,
};
const DEFAULT_TEAM = {
  id: "team-default",
  name: "Default",
  slug: "default",
  isDefault: true,
  joinPolicy: "OPEN",
  orgId: PERSONAL_ORG.id,
};
const OK_USAGE: CoPilotUsagePublic = {
  tier: "PRO",
  daily: null,
  weekly: null,
  reset_cost: 0,
  state: "ok",
  limiting_window: null,
  resets_at: null,
};

// The organization each request named (empty for none), by what it asked for.
function recordRequests() {
  const asked = {
    usage: [] as string[],
    transports: [] as string[],
    connections: [] as string[],
    credentials: [] as string[],
  };
  function named(request: Request) {
    return request.headers.get(ORG_HEADER_NAME) ?? "";
  }
  server.use(...budgetHandlers({ usage: OK_USAGE }));
  server.use(
    getGetV2GetCopilotUsageMockHandler(({ request }) => {
      asked.usage.push(named(request));
      return OK_USAGE;
    }),
    getGetV2ListChatTransportsMockHandler(({ request }) => {
      asked.transports.push(named(request));
      return {
        transports: [
          {
            auth_provider: "platform",
            credential_id: null,
            label: "AutoGPT",
            available: true,
            default: true,
          },
        ],
      };
    }),
    getGetV2ListChatConnectionsMockHandler(({ request }) => {
      asked.connections.push(named(request));
      return { offers: [connection("platform")] };
    }),
    getGetV1ListCredentialsMockHandler(({ request }) => {
      asked.credentials.push(named(request));
      return [];
    }),
  );
  return asked;
}

beforeEach(() => {
  resetCopilotChatRegistry();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.setState({ initialPrompt: null });
  sessionStorage.clear();
  setTrialUser("test-user");
});

afterEach(() => {
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

describe("A new chat before the workspace opens", () => {
  it("asks for its organization's connections once the workspace has opened, in it", async () => {
    const asked = recordRequests();
    // A page load: the chat renders before the workspace opens.
    useOrgTeamStore.setState({
      activeOrgID: null,
      activeTeamID: null,
      orgs: [],
      teams: [],
      isLoaded: false,
    });
    renderChat("");
    // The chat asks for its usage at once, before the workspace opens.
    await waitFor(() => expect(asked.usage.length).toBeGreaterThan(0));

    act(() => {
      useOrgTeamStore.getState().setPersonalScope(PERSONAL_ORG, DEFAULT_TEAM);
    });

    await waitFor(() => expect(asked.transports).toContain(PERSONAL_ORG.id));
    expect(asked.transports).toEqual([PERSONAL_ORG.id]);
    expect(asked.connections.every((org) => org === PERSONAL_ORG.id)).toBe(
      true,
    );
    expect(asked.credentials.every((org) => org === PERSONAL_ORG.id)).toBe(
      true,
    );
  });
});
