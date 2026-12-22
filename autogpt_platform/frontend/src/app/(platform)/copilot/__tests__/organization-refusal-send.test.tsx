import {
  getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler,
  getGetV2GetPendingReviewsForChatSessionMockHandler,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { toast } from "@/components/molecules/Toast/use-toast";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  createStreamHold,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { cleanup, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import { getTurnRuntime } from "../stream/turnRuntime";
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
// - Archived: the chat says why, and the organization stays open, since it
//   can still be read.
// The sender reads why in their own words, never the backend's, which are
// only the key the app recognises a refusal by.

const flags = vi.hoisted(() => ({ runtime: false }));
const sentry = vi.hoisted(() => ({
  captureMessage: vi.fn(),
  captureException: vi.fn(),
}));

vi.mock("@sentry/nextjs", async (importActual) => {
  const actual = await importActual<typeof import("@sentry/nextjs")>();
  // Most of the SDK is re-exported from @sentry/node and is not an own key
  // of this namespace, so a spread would drop it; inherit it instead.
  return Object.assign(Object.create(actual), sentry);
});
vi.mock("@/components/molecules/Toast/use-toast", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return { ...actual, toast: vi.fn(actual.toast) };
});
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

const SESSION_URL = `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}`;
const TEAM = "org-acme";
const PERSONAL = "org-personal";
// The backend's refusals, word for word.
const NOT_A_MEMBER = "User is not an active member of this organization";
const DELETED = "This organization has been deleted";
const ARCHIVED =
  "This organization is archived, so nothing new can start in it.";
// What the sender reads for them.
const NOT_A_MEMBER_COPY = "You aren't an active member of this organization";
const ARCHIVED_COPY =
  "This organization is archived, so nothing new can start in it";
const NOT_SENT = "This message wasn't sent.";
const REPORTED = "The system maintainer has been notified of the issue";
const REFUSED = /The request was refused/;
const LIVE_PARTIAL = "Looking at your calendar";

function resetChat() {
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.setState({ initialPrompt: null });
  window.localStorage.clear();
}

beforeEach(() => {
  resetChat();
  sentry.captureMessage.mockClear();
  sentry.captureException.mockClear();
  vi.mocked(toast).mockClear();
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

// The backend's error handler's body for a refusal with *detail*.
function refusal(path: string, detail: string) {
  return HttpResponse.json(
    {
      message: `Failed to process POST ${path}`,
      detail,
      hint: "Adjust the request and retry.",
    },
    { status: 403 },
  );
}

function noReviews() {
  return [
    getGetV2GetPendingReviewsForChatSessionMockHandler([]),
    getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler([]),
  ];
}

// Every send is refused with *detail*.
function refuseSends(detail: string) {
  server.use(
    ...noReviews(),
    http.post(`${SESSION_URL}/stream`, () =>
      refusal(`/api/chat/sessions/${TEST_SESSION_ID}/stream`, detail),
    ),
  );
}

// A send is answered with a turn that stays running, and every follow-up
// queued behind it is refused with *detail*.
function refuseFollowUps(detail: string) {
  const { hold } = createStreamHold(4);
  server.use(
    ...noReviews(),
    http.post(`${SESSION_URL}/stream`, ({ request }) =>
      streamSseResponse(runningTurnChunks(), {
        hold,
        abortSignal: request.signal,
      }),
    ),
    http.post(`${SESSION_URL}/messages/pending`, () =>
      refusal(`/api/chat/sessions/${TEST_SESSION_ID}/messages/pending`, detail),
    ),
  );
}

function runningTurnChunks() {
  return [
    { type: "start" as const, messageId: "running-turn" },
    { type: "start-step" as const },
    { type: "text-start" as const, id: "running-text" },
    // The trailing space lets the smoother release the last word.
    {
      type: "text-delta" as const,
      id: "running-text",
      delta: `${LIVE_PARTIAL} `,
    },
    { type: "text-end" as const, id: "running-text" },
    { type: "finish-step" as const },
    { type: "finish" as const },
  ];
}

// The refusal reached no error report: not the banner's "we were notified",
// and not Sentry.
function expectNothingReported() {
  expect(screen.queryByText(REFUSED)).toBeNull();
  expect(screen.queryByText(REPORTED)).toBeNull();
  expect(sentry.captureMessage).not.toHaveBeenCalled();
  expect(sentry.captureException).not.toHaveBeenCalled();
}

// Nothing on screen speaks of the sender in the third person, as the
// backend's words do.
function expectNoBackendWording() {
  expect(screen.queryByText(/\bUser\b/)).toBeNull();
}

function toastDescriptions() {
  return vi
    .mocked(toast)
    .mock.calls.map(([options]) => String(options.description ?? ""));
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
      // The refusal has been handled, which the switch alone doesn't show:
      // the banner says so, or, where the personal organization's empty chat
      // has taken the screen, the chat's runtime holds the refusal.
      if (runtime) {
        await waitFor(() =>
          expect(
            getTurnRuntime(TEST_SESSION_ID).getSnapshot().error,
          ).not.toBeNull(),
        );
      } else {
        expect(await screen.findByText(NOT_SENT)).toBeDefined();
      }
      expectNothingReported();
      expectNoBackendWording();
    },
  );

  it("says why a send in an archived organization wasn't sent, and stays there", async () => {
    refuseSends(ARCHIVED);
    renderHost();

    await typeAndSend("Draft the weekly update");

    // The banner says it; the transport's transcript may repeat it.
    expect((await screen.findAllByText(ARCHIVED_COPY)).length).toBeGreaterThan(
      0,
    );
    expect(await screen.findByText(NOT_SENT)).toBeDefined();
    expectNothingReported();
    expectNoBackendWording();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(TEAM);
  });

  it.each([
    [
      "removed from the organization",
      NOT_A_MEMBER,
      NOT_A_MEMBER_COPY,
      PERSONAL,
    ],
    ["in an archived organization", ARCHIVED, ARCHIVED_COPY, TEAM],
  ])(
    "tells a sender %s why a follow-up wasn't sent, in their words",
    async (_who, detail, copy, openAfter) => {
      refuseFollowUps(detail);
      renderHost();
      await typeAndSend("Plan my week");
      await screen.findByText(LIVE_PARTIAL, undefined, { timeout: 5000 });

      const user = userEvent.setup();
      await user.type(
        screen.getByLabelText(/chat message input/i),
        "Also check Friday",
      );
      await user.click(screen.getByRole("button", { name: "Queue message" }));

      await waitFor(() => expect(toast).toHaveBeenCalled());
      const said = toastDescriptions().join("\n");
      expect(said).toContain(copy);
      expect(said).not.toMatch(/\bUser\b/);
      expect(useOrgTeamStore.getState().activeOrgID).toBe(openAfter);
    },
  );
});
