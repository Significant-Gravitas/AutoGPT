import { CopilotChatActionsProvider } from "@/app/(platform)/copilot/components/CopilotChatActionsProvider/CopilotChatActionsProvider";
import { CopilotPendingReviews } from "@/app/(platform)/copilot/components/CopilotPendingReviews/CopilotPendingReviews";
import {
  getGetV2GetSessionMockHandler200,
  getGetV2GetSessionResponseMock200,
  getGetV2ListSessionsMockHandler200,
  getPostV2CreateSessionMockHandler200,
  getPostV2CreateSessionResponseMock200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetV2GetPendingReviewsForChatSessionMockHandler,
  getPostV2ProcessReviewActionMockHandler200,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, expect, onTestFinished, test, vi } from "vitest";
import { useExpertChatDrawer } from "../useExpertChatDrawer";

vi.mock("@/app/(platform)/copilot/helpers", async (importActual) => ({
  ...(await importActual<typeof import("@/app/(platform)/copilot/helpers")>()),
  getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
}));

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
}));

const orgTeamState = useOrgTeamStore.getState();
afterEach(() => useOrgTeamStore.setState(orgTeamState, true));

const REVIEW: PendingHumanReviewModel = {
  node_exec_id: "copilot-node-gmail:ab12",
  node_id: "copilot-node-gmail",
  user_id: "user-1",
  session_id: "chat-1",
  graph_exec_id: null,
  graph_id: null,
  graph_version: null,
  payload: { to: "ada@example.com" },
  instructions: "Gmail Send",
  editable: true,
  status: "WAITING",
  created_at: new Date(),
};

// The drawer's own chat, with a review card in it while it has no session.
function StartingChat({
  organizationId = null,
}: {
  organizationId?: string | null;
}) {
  const chat = useExpertChatDrawer({
    target: {
      expertId: null,
      name: "Otto",
      role: "",
      avatarUrl: null,
      organizationId,
    },
    isOpen: true,
    threadKey: 0,
    resumeLatest: false,
    seedPrompt: null,
  });
  return (
    <CopilotChatActionsProvider onSend={chat.onActionSend}>
      <button type="button" onClick={() => void chat.onSend("Draft the memo")}>
        Send a prompt
      </button>
      <CopilotPendingReviews
        chatSessionId="chat-1"
        organizationId={organizationId}
        teamId={null}
      />
      <output>{JSON.stringify(chat.messages)}</output>
      <Toaster />
    </CopilotChatActionsProvider>
  );
}

function serveOneReview() {
  let waiting = [REVIEW];
  server.use(
    getGetV2ListSessionsMockHandler200({ sessions: [], total: 0 }),
    getGetV2GetPendingReviewsForChatSessionMockHandler(() => waiting),
    getPostV2ProcessReviewActionMockHandler200(() => {
      waiting = [];
      return { approved_count: 1, rejected_count: 0, failed_count: 0 };
    }),
  );
}

/** The titles of the error notices on screen. */
function errorNotices() {
  return Array.from(
    document.querySelectorAll("[data-sonner-toast][data-type='error']"),
    (notice) => notice.querySelector("[data-title]")?.textContent,
  );
}

test("a review approved while its chat is still starting is reported once", async () => {
  let isCreating = false;
  const prompts: string[] = [];
  let start = () => {};
  const started = new Promise<void>((resolve) => {
    start = resolve;
  });
  // For a failed assertion; a passing run lets it go itself, below.
  onTestFinished(() => start());
  serveOneReview();
  server.use(
    getPostV2CreateSessionMockHandler200(async () => {
      isCreating = true;
      await started;
      return getPostV2CreateSessionResponseMock200({ id: "chat-2" });
    }),
    getGetV2GetSessionMockHandler200(
      getGetV2GetSessionResponseMock200({
        id: "chat-2",
        messages: [],
        active_stream: null,
      }),
    ),
    http.post("*/api/chat/sessions/chat-2/stream", async ({ request }) => {
      prompts.push(await request.clone().text());
      return streamSseResponse(assistantTextChunks("On it."), {
        abortSignal: request.signal,
      });
    }),
  );
  const user = userEvent.setup();
  render(<StartingChat />);
  await screen.findAllByRole("button", { name: /^Approve/ });
  await user.click(screen.getByRole("button", { name: "Send a prompt" }));
  await waitFor(() => expect(isCreating).toBe(true));

  await user.click(screen.getAllByRole("button", { name: /^Approve/ })[0]);

  expect(
    await screen.findByText(/^Saved review decisions still apply/),
  ).toBeDefined();
  expect(errorNotices()).toEqual(["Couldn't send the review follow-up"]);

  // The chat starts, the prompt that was waiting for it goes out, and neither
  // adds a notice.
  start();
  await waitFor(() => expect(prompts.join()).toContain("Draft the memo"));
  expect(await screen.findByText(/On it[.]/)).toBeDefined();
  expect(errorNotices()).toEqual(["Couldn't send the review follow-up"]);
});

test.each([
  {
    chat: "an organization's chat",
    org: ACME,
    open: PERSONAL,
    says: /^Acme has no plan[.] Saved review decisions still apply/,
    offersPlans: false,
  },
  {
    chat: "a personal chat",
    org: PERSONAL,
    open: ACME,
    says: /^Choose one to keep chatting — saved review decisions still apply/,
    offersPlans: true,
  },
])(
  "a review's follow-up that can't start $chat for want of a plan shows that chat's plan notice once",
  async ({ org, open, says, offersPlans }) => {
    useOrgTeamStore.setState({
      activeOrgID: open.id,
      personalOrgID: PERSONAL.id,
      orgs: [PERSONAL, ACME],
      isLoaded: true,
    });
    serveOneReview();
    server.use(
      http.post("*/api/chat/sessions", () =>
        HttpResponse.json({ detail: "Acme has no plan." }, { status: 402 }),
      ),
    );
    const user = userEvent.setup();
    render(<StartingChat organizationId={org.id} />);

    const [approve] = await screen.findAllByRole("button", {
      name: /^Approve/,
    });
    await user.click(approve);

    expect(await screen.findByText(says)).toBeDefined();
    expect(errorNotices()).toEqual(["Sending needs an active plan"]);
    expect(screen.queryAllByText("See plans")).toHaveLength(
      offersPlans ? 1 : 0,
    );
  },
);
