import { TEST_BACKEND_BASE_URL } from "@/app/(platform)/copilot/__tests__/sse-helpers";
import { folder } from "@/app/(platform)/copilot/components/ApprovalQueue/__tests__/fixtures";
import { useHeldAnswersStore } from "@/app/(platform)/copilot/components/ApprovalQueue/heldAnswersStore";
import { resetCopilotChatRegistry } from "@/app/(platform)/copilot/copilotChatRegistry";
import {
  getGetV2GetSessionResponseMock200,
  getPostV2CreateSessionResponseMock200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetExpertActivityMockHandler,
  getGetExpertMockHandler,
  getGetExpertResponseMock200,
  getListExpertRunsMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetHomeDashboardMockHandler,
  getGetHomeDashboardResponseMock200,
} from "@/app/api/__generated__/endpoints/home/home.msw";
import { getListMyExpertMemoryFactsMockHandler200 } from "@/app/api/__generated__/endpoints/memory/memory.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import ExpertDetailPage from "../page";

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

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: () => "/team/expert-maria",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({ expertId: "expert-maria" }),
  notFound: vi.fn(),
}));

const CHAT = "chat-with-maria";
const MARIA = getGetExpertResponseMock200({
  id: "expert-maria",
  name: "Maria",
  organization_id: ACME.id,
  team_id: null,
  is_archived: false,
  avatar_url: null,
  workflows: [],
  skills: [],
});

/** Acme's server: it knows the chat only in a request that names Acme. */
function serveAcmeChat(cards: PendingHumanReviewModel[]) {
  const waiting = new Map(
    cards.map((card) => [
      card.node_exec_id,
      {
        ...card,
        session_id: CHAT,
        organization_id: ACME.id,
        team_id: null,
      },
    ]),
  );
  const seen = {
    /** Requests about the chat that named another organization, or none. */
    lost: [] as string[],
    answers: [] as { id: string; approved: boolean }[],
    continues: 0,
  };

  function inAcme(request: Request, answer: () => Response) {
    if (
      request.headers.get("X-Org-Id") === ACME.id &&
      !request.headers.get("X-Team-Id")
    )
      return answer();
    seen.lost.push(`${request.method} ${new URL(request.url).pathname}`);
    return HttpResponse.json(
      { detail: `Chat session ${CHAT} not found` },
      { status: 404 },
    );
  }

  server.use(
    http.get("*/api/chat/sessions", () =>
      HttpResponse.json({ sessions: [], total: 0 }),
    ),
    http.post("*/api/chat/sessions", () =>
      HttpResponse.json(
        getPostV2CreateSessionResponseMock200({
          id: CHAT,
          organization_id: ACME.id,
          team_id: null,
        }),
      ),
    ),
    http.get(`*/api/chat/sessions/${CHAT}`, ({ request }) =>
      inAcme(request, () =>
        HttpResponse.json(
          getGetV2GetSessionResponseMock200({
            id: CHAT,
            organization_id: ACME.id,
            team_id: null,
            expert_id: MARIA.id,
            messages: [],
            active_stream: null,
          }),
        ),
      ),
    ),
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${CHAT}/stream`,
      ({ request }) =>
        streamSseResponse(assistantTextChunks("I need your approval."), {
          abortSignal: request.signal,
        }),
    ),
    http.get(`*/api/review/session/${CHAT}`, ({ request }) =>
      inAcme(request, () => HttpResponse.json([...waiting.values()])),
    ),
    http.get(`*/api/review/session/${CHAT}/answered`, ({ request }) =>
      inAcme(request, () => HttpResponse.json([])),
    ),
    http.post(`*/api/review/session/${CHAT}/continue`, ({ request }) =>
      inAcme(request, () => {
        seen.continues += 1;
        return new HttpResponse(null, { status: 204 });
      }),
    ),
    http.post("*/api/review/action", async ({ request }) => {
      const { reviews } = (await request.clone().json()) as {
        reviews: { node_exec_id: string; approved: boolean }[];
      };
      return inAcme(request, () => {
        for (const { node_exec_id: id, approved } of reviews) {
          waiting.delete(id);
          seen.answers.push({ id, approved });
        }
        return HttpResponse.json({
          approved_count: reviews.filter((r) => r.approved).length,
          rejected_count: reviews.filter((r) => !r.approved).length,
          failed_count: 0,
          awaiting_other_cards: waiting.size > 0,
        });
      });
    }),
  );
  return seen;
}

function workIn(open: typeof ACME) {
  useOrgTeamStore.setState({
    activeOrgID: open.id,
    activeTeamID: null,
    personalOrgID: PERSONAL.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
}

async function askMaria() {
  const user = userEvent.setup();
  render(<ExpertDetailPage />);
  await user.click(await screen.findByRole("button", { name: "Chat" }));
  const panel = await screen.findByRole("complementary", {
    name: "Chat with Maria",
  });
  await user.type(
    within(panel).getByPlaceholderText("Message Maria…"),
    "File the Q3 reports{enter}",
  );
  await within(panel).findByText("I need your approval.");
  return { user, panel };
}

beforeEach(() => {
  server.use(
    getGetHomeDashboardMockHandler(
      getGetHomeDashboardResponseMock200({ attention: [] }),
    ),
    getGetExpertMockHandler(MARIA),
    getListMyExpertMemoryFactsMockHandler200({
      expert_id: MARIA.id,
      items: [],
    }),
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getListExpertRunsMockHandler([]),
    getGetExpertActivityMockHandler({ timezone: "UTC", days: [] }),
  );
});

const orgTeamState = useOrgTeamStore.getState();
afterEach(() => {
  resetCopilotChatRegistry();
  useHeldAnswersStore.setState({ answers: {} });
  useOrgTeamStore.setState(orgTeamState, true);
});

test.each([
  ["Approve", true, "the chat's organization open", ACME],
  ["Reject", false, "the chat's organization open", ACME],
  ["Approve", true, "another organization open", PERSONAL],
])(
  "%s answers a card waiting in the expert's chat (%s), with %s",
  async (button, approved, _open, open) => {
    const card = folder("a", "Q3 reports");
    workIn(open);
    const seen = serveAcmeChat([card]);

    const { user, panel } = await askMaria();
    await within(panel).findByRole("heading", {
      name: "Create library folder Q3 reports",
    });
    await user.click(within(panel).getByRole("button", { name: button }));

    await waitFor(() =>
      expect(seen.answers).toEqual([{ id: card.node_exec_id, approved }]),
    );
    expect(seen.lost).toEqual([]);
  },
);

test("Open in Chat opens the chat in its own organization", async () => {
  workIn(PERSONAL);
  serveAcmeChat([]);

  const { panel } = await askMaria();

  const link = within(panel).getByRole("link", { name: "Open in Chat" });
  expect(link.getAttribute("href")).toBe(
    `/copilot?sessionId=${CHAT}&organizationId=${ACME.id}&teamId=__org_home__`,
  );
});

test("the expert's chat continues with one of two cards answered", async () => {
  workIn(ACME);
  const seen = serveAcmeChat([folder("a", "Alpha"), folder("b", "Beta")]);

  const { user, panel } = await askMaria();
  await within(panel).findByRole("heading", {
    name: "Create library folder Alpha",
  });
  await user.click(
    within(panel).getAllByRole("button", { name: "Approve" })[0],
  );
  await user.click(
    await within(panel).findByRole("button", { name: /continue/i }),
  );

  await waitFor(() => expect(seen.continues).toBe(1));
  expect(seen.lost).toEqual([]);
});
