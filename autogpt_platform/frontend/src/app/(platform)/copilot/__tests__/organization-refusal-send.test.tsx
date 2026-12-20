import {
  getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler,
  getGetV2GetPendingReviewsForChatSessionMockHandler,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { cleanup, screen, waitFor } from "@testing-library/react";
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

// A message sent in a team organization the sender can no longer act in, or
// in one that is archived, refused as the backend refuses it: the real chat,
// on either stream path, against a mocked backend.
// - Removed or deleted: the personal organization opens, as it does for any
//   request the backend refuses that way, and no error is reported as a bug.
// - Archived: the chat says why in the backend's words, and the
//   organization stays open, since it can still be read.

const flags = vi.hoisted(() => ({ runtime: false }));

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
// Signed in, and naming the open organization as the real headers do.
vi.mock("../helpers", async (importActual) => {
  const actual = await importActual<typeof import("../helpers")>();
  const { getOrgContextHeaders } = await import("@/services/org-team/headers");
  return {
    ...actual,
    getCopilotAuthHeaders: async () => ({
      "x-test-auth": "yes",
      ...getOrgContextHeaders(),
    }),
  };
});
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "test-user" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
vi.mock("@/services/feature-flags/use-get-flag", () => ({
  Flag: {
    CHAT_MODE_OPTION: "CHAT_MODE_OPTION",
    COPILOT_STREAM_RUNTIME: "copilot-stream-runtime",
  },
  useGetFlag: (flag: string) =>
    flag === "copilot-stream-runtime" && flags.runtime,
}));
vi.mock("@/hooks/usePlatformPayment", () => ({
  usePlatformPayment: () => ({ isPaymentEnabled: true, isResolved: true }),
}));

const STREAM = `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}/stream`;
const TEAM = "org-acme";
const PERSONAL = "org-personal";
const NOT_A_MEMBER = "User is not an active member of this organization";
const DELETED = "This organization has been deleted";
const ARCHIVED =
  "This organization is archived, so nothing new can start in it.";
const REPORTED = "The system maintainer has been notified of the issue";
const REFUSED = /The request was refused/;

function resetChat() {
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.setState({ initialPrompt: null });
  window.localStorage.clear();
}

beforeEach(() => {
  resetChat();
  useOrgTeamStore.setState({
    activeOrgID: TEAM,
    activeTeamID: null,
    personalOrgID: PERSONAL,
    orgs: [
      {
        id: PERSONAL,
        name: "Personal",
        slug: "personal",
        avatarUrl: null,
        isPersonal: true,
        memberCount: 1,
      },
      {
        id: TEAM,
        name: "Acme",
        slug: "acme",
        avatarUrl: null,
        isPersonal: false,
        memberCount: 3,
      },
    ],
    isLoaded: true,
  });
});

afterEach(() => {
  cleanup();
  resetChat();
});

// Every send is refused with *detail*, as the backend's error handler words a
// refusal.
function refuseSends(detail: string) {
  server.use(
    getGetV2GetPendingReviewsForChatSessionMockHandler([]),
    getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler([]),
    http.post(STREAM, () =>
      HttpResponse.json(
        {
          message: `Failed to process POST /api/chat/sessions/${TEST_SESSION_ID}/stream`,
          detail,
          hint: "Adjust the request and retry.",
        },
        { status: 403 },
      ),
    ),
  );
}

describe.each([
  ["the stream runtime", true],
  ["the chat transport", false],
])("a send refused in the organization, on %s", (_path, runtime) => {
  beforeEach(() => {
    flags.runtime = runtime;
  });

  it.each([
    ["removed from it", NOT_A_MEMBER],
    ["whose organization was deleted", DELETED],
  ])(
    "opens the personal organization for a sender %s, with nothing reported",
    async (_who, detail) => {
      refuseSends(detail);
      renderHost();

      await typeAndSend("Draft the weekly update");

      await waitFor(() =>
        expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL),
      );
      expect(screen.queryByText(REFUSED)).toBeNull();
      expect(screen.queryByText(REPORTED)).toBeNull();
    },
  );

  it("says why a send in an archived organization wasn't sent, and stays there", async () => {
    refuseSends(ARCHIVED);
    renderHost();

    await typeAndSend("Draft the weekly update");

    // The banner says it; the transport's transcript may repeat it.
    expect((await screen.findAllByText(ARCHIVED)).length).toBeGreaterThan(0);
    expect(screen.getByText("This message wasn't sent.")).toBeDefined();
    expect(screen.queryByText(REFUSED)).toBeNull();
    expect(screen.queryByText(REPORTED)).toBeNull();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(TEAM);
  });
});
