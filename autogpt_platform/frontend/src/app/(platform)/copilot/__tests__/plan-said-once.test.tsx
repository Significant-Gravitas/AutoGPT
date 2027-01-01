import { screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { ExpertChatDrawer } from "@/app/(platform)/experts/components/ExpertChatDrawer/ExpertChatDrawer";
import { SelectedRunView } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/selected-views/SelectedRunView/SelectedRunView";
import { getGetV2ListSessionsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetV1GetExecutionDetailsMockHandler,
  getGetV1GetExecutionDetailsResponseMock,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { AgentExecutionStatus } from "@/app/api/__generated__/models/agentExecutionStatus";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { FloatingReviewsPanel } from "@/components/organisms/FloatingReviewsPanel/FloatingReviewsPanel";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { render } from "@/tests/integrations/test-utils";
import { setTrialUser } from "@/tests/integrations/trial-fixtures";
import { folder } from "../components/ApprovalQueue/__tests__/fixtures";
import { resetCopilotChatRegistry } from "../copilotChatRegistry";
import { useCopilotStreamStore } from "../copilotStreamStore";
import {
  openChat,
  serve,
  TEAM_CHAT,
  usage,
  workIn,
} from "./chat-organization-helpers";
import { sessionDetail, TEST_BACKEND_BASE_URL } from "./sse-helpers";

// Wherever something waits for an answer that a stopped plan keeps off, the page
// says why, and says it once: with the plan's line where it stands, else under
// the cards.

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
vi.mock("../helpers", async (importActual) => ({
  ...(await importActual<typeof import("../helpers")>()),
  getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "test-user" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
  usePathname: () => "/copilot",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

const orgTeamState = useOrgTeamStore.getState();

beforeEach(() => {
  resetCopilotChatRegistry();
  useCopilotStreamStore.getState().resetAll();
  setTrialUser("test-user");
});

afterEach(() => {
  useAuthStore.setState({ user: null, hasLoadedUser: false });
  useOrgTeamStore.setState(orgTeamState, true);
});

const EXPERT_ID = "3f8b0f7e-9f30-4a3b-a6a1-000000000001";
const CARD = { ...folder("a", "Alpha"), organization_id: ACME.id };
const STEP: PendingHumanReviewModel = {
  node_exec_id: "ne-1",
  node_id: "n-1",
  user_id: "test-user",
  graph_exec_id: "run-1",
  payload: { to: "x@y.com" },
  action: "Send Email",
  editable: false,
  status: "WAITING",
  created_at: new Date(),
  organization_id: ACME.id,
};
const AGENT = getGetV2GetLibraryAgentResponseMock({
  id: "library-agent",
  graph_id: "graph-1",
  name: "Weekly report",
  organization_id: ACME.id,
  team_id: null,
});

interface ChatArgs {
  expertID?: string;
  isRoutineRun?: boolean;
}

// A chat of Acme's, in which a card waits.
function serveChat({ expertID, isRoutineRun = false }: ChatArgs = {}) {
  serve({ team: usage("NO_TIER", 100) });
  server.use(
    getListExpertIdentitiesMockHandler([]),
    http.get("*/api/chat/sessions/:sessionId", ({ params }) =>
      HttpResponse.json({
        ...sessionDetail({
          expert_id: expertID,
          metadata: {
            dry_run: false,
            builder_graph_id: null,
            team_routine_run: isRoutineRun,
          },
        }),
        id: String(params.sessionId),
        organization_id: ACME.id,
      }),
    ),
    http.get("*/api/review/session/:sessionId", () =>
      HttpResponse.json([CARD]),
    ),
    http.get("*/api/review/session/:sessionId/answered", () =>
      HttpResponse.json([]),
    ),
  );
}

// A workflow's run of Acme's that waits for a review.
function serveRun() {
  const run = {
    ...getGetV1GetExecutionDetailsResponseMock(),
    id: "run-1",
    graph_id: "graph-1",
    status: AgentExecutionStatus.REVIEW,
    preset_id: null,
    stats: null,
    organization_id: ACME.id,
    team_id: null,
    inputs: {},
    outputs: {},
    node_executions: [],
  };
  server.use(
    getGetV1GetExecutionDetailsMockHandler(run),
    http.get("*/api/review/execution/:runId", () => HttpResponse.json([STEP])),
  );
}

interface Place {
  name: string;
  open: () => Promise<void> | void;
  // Whether the plan's line stands there.
  hasLine: boolean;
}

const PLACES: Place[] = [
  {
    name: "an open chat, in its message box",
    hasLine: true,
    open() {
      serveChat();
      openChat(TEAM_CHAT);
    },
  },
  {
    name: "the run of a routine, which nobody writes in",
    hasLine: false,
    open() {
      serveChat({ isRoutineRun: true });
      openChat(TEAM_CHAT);
    },
  },
  {
    name: "the chat of an expert who was let go",
    hasLine: false,
    open() {
      serveChat({ expertID: EXPERT_ID });
      openChat(TEAM_CHAT);
    },
  },
  {
    name: "an expert's chat in the drawer",
    hasLine: false,
    open() {
      serveChat({ expertID: EXPERT_ID });
      server.use(
        getGetV2ListSessionsMockHandler200({
          sessions: [
            {
              id: TEAM_CHAT,
              created_at: "2026-05-13T00:00:00Z",
              updated_at: "2026-05-13T00:00:00Z",
              is_processing: false,
              organization_id: ACME.id,
            },
          ],
          total: 1,
        }),
      );
      render(
        <ExpertChatDrawer
          target={{
            expertId: EXPERT_ID,
            name: "Zara",
            role: "GTM Strategist",
            avatarUrl: null,
            organizationId: ACME.id,
          }}
          onClose={() => undefined}
        />,
      );
    },
  },
  {
    name: "a task on its workflow's page",
    hasLine: true,
    open() {
      serveRun();
      render(<SelectedRunView agent={AGENT} runId="run-1" />);
    },
  },
  {
    name: "a task whose workflow is of another organization",
    hasLine: false,
    open() {
      serveRun();
      render(
        <SelectedRunView
          agent={{ ...AGENT, organization_id: PERSONAL.id }}
          runId="run-1"
        />,
      );
    },
  },
  {
    name: "the builder",
    hasLine: false,
    async open() {
      serveRun();
      render(
        <FloatingReviewsPanel
          executionId="run-1"
          graphId="graph-1"
          organizationId={ACME.id}
          teamId={null}
        />,
      );
      (await screen.findByRole("button", { name: /Review Pending/ })).click();
    },
  },
];

const LINE =
  /^Acme('s plan (ended on|was canceled)| has no plan yet).*(read-only for now|open to read|start when it has one|start again with a new plan)/;
const NOTE = /^(This waits|These wait) until Acme/;

describe.each(PLACES)("$name", ({ open, hasLine }) => {
  it.each(STOPPED)(
    "says once why nothing can be answered while the plan is %s",
    async (state) => {
      workIn(ACME);
      servePlan(state);
      server.use(getGetPlatformConfigMockHandler({ payment_enabled: true }));
      await open();

      await screen.findByRole("button", { name: "Approve" });
      await waitFor(() =>
        expect(screen.getByRole("button", { name: "Approve" })).toHaveProperty(
          "disabled",
          true,
        ),
      );
      await waitFor(() => {
        expect(screen.queryAllByText(LINE)).toHaveLength(hasLine ? 1 : 0);
        expect(screen.queryAllByText(NOTE)).toHaveLength(hasLine ? 0 : 1);
      });
    },
  );
});
