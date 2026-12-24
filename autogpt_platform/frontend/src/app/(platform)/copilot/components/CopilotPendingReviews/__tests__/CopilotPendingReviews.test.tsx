import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { http, HttpResponse } from "msw";
import {
  getGetV2GetPendingReviewsForChatSessionMockHandler,
  getGetV2GetPendingReviewsForExecutionMockHandler,
  getPostV2ProcessReviewActionMockHandler200,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import type { ReviewRequest } from "@/app/api/__generated__/models/reviewRequest";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  cleanup,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import type { UIDataTypes, UIMessage, UITools } from "ai";
import { extractReviewTargets } from "../../ChatMessagesContainer/helpers";
import { reviewRefetchKey } from "../../ChatMessagesContainer/reviewRefetchKey";
import { CopilotPendingReviews } from "../CopilotPendingReviews";

const onSend = vi.fn();
vi.mock("../../CopilotChatActionsProvider/useCopilotChatActions", () => ({
  useCopilotChatActions: () => ({ onSend }),
}));

vi.mock("@/hooks/useIsBillingEnabled", () => ({
  useIsBillingEnabled: () => true,
}));

afterEach(() => {
  cleanup();
  onSend.mockReset();
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
});

function makeReview(
  overrides: Partial<PendingHumanReviewModel> = {},
): PendingHumanReviewModel {
  return {
    node_exec_id: "copilot-node-blk:ab12",
    node_id: "copilot-node-blk",
    user_id: "u-1",
    session_id: "chat-1",
    graph_exec_id: null,
    graph_id: null,
    graph_version: null,
    payload: { path: "/reports" },
    instructions: "Create Folder",
    editable: true,
    status: "WAITING",
    created_at: new Date(),
    ...overrides,
  };
}

test("a chat's queue is read from the chat, and the resume is AutoPilot's", async () => {
  let waiting = [makeReview()];
  server.use(
    getGetV2GetPendingReviewsForChatSessionMockHandler(() => waiting),
    getGetV2GetPendingReviewsForExecutionMockHandler([
      makeReview({ instructions: "Not this chat's review" }),
    ]),
    getPostV2ProcessReviewActionMockHandler200(() => {
      waiting = [];
      return { approved_count: 1, rejected_count: 0, failed_count: 0 };
    }),
  );

  render(
    <CopilotPendingReviews
      organizationId={null}
      teamId={null}
      chatSessionId="chat-1"
    />,
  );

  expect((await screen.findAllByText("Create Folder")).length).toBeGreaterThan(
    0,
  );
  expect(screen.queryByText("Not this chat's review")).toBeNull();

  await userEvent.click(screen.getAllByRole("button", { name: /^Approve/ })[0]);

  await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1), {
    timeout: 3000,
  });
  expect(onSend.mock.calls[0][0]).toContain("resume_capability");
});

test.each([
  { scope: "chat", isRun: false },
  { scope: "workflow run", isRun: true },
])(
  "reports a failed follow-up after saving the $scope review",
  async ({ isRun }) => {
    const review = makeReview(
      isRun ? { session_id: null, graph_exec_id: "exec-9" } : {},
    );
    let waiting = [review];
    const decisions: ReviewRequest[] = [];
    onSend.mockRejectedValue(new Error("Connection lost"));
    server.use(
      getGetV2GetPendingReviewsForChatSessionMockHandler(() => waiting),
      getGetV2GetPendingReviewsForExecutionMockHandler(() => waiting),
      getPostV2ProcessReviewActionMockHandler200(async ({ request }) => {
        decisions.push((await request.json()) as ReviewRequest);
        waiting = [];
        return { approved_count: 1, rejected_count: 0, failed_count: 0 };
      }),
    );

    render(
      <>
        {isRun ? (
          <CopilotPendingReviews
            organizationId={null}
            teamId={null}
            runs={[{ graphExecId: "exec-9" }]}
          />
        ) : (
          <CopilotPendingReviews
            organizationId={null}
            teamId={null}
            chatSessionId="chat-1"
          />
        )}
        <Toaster />
      </>,
    );

    const [approve] = await screen.findAllByRole("button", {
      name: /^Approve/,
    });
    await userEvent.click(approve);

    await screen.findByText(
      isRun
        ? /saved review decisions still apply[.] Open the workflow run/
        : /saved review decisions still apply[.] Check the chat before asking Otto to continue/,
    );
    expect(
      screen.getByText("Couldn't send the review follow-up"),
    ).toBeDefined();
    expect(decisions).toHaveLength(1);
    expect(decisions[0].reviews).toEqual([
      expect.objectContaining({
        node_exec_id: review.node_exec_id,
        approved: true,
      }),
    ]);
    expect(onSend).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("button", { name: /^Approve/ })).toBeNull();
  },
);

const ORG_NEEDS_A_PLAN = "This organization needs an active plan.";
const ORGS = [
  { id: "org-personal", name: "Ada's Org", slug: "ada", isPersonal: true },
  { id: "org-acme", name: "Acme", slug: "acme", isPersonal: false },
  { id: "org-other", name: "Other Inc", slug: "other", isPersonal: false },
].map((org) => ({ ...org, avatarUrl: null, memberCount: 2 }));

test.each([
  {
    chat: "a team organization's chat",
    organizationId: "org-acme",
    open: "org-personal",
    says: /^This organization needs an active plan[.] Saved review decisions/,
    offersPlans: false,
  },
  {
    chat: "a personal chat",
    organizationId: "org-personal",
    open: "org-other",
    says: /^Choose one to keep chatting — saved review decisions/,
    offersPlans: true,
  },
  {
    chat: "a chat from before organizations",
    organizationId: null,
    open: "org-other",
    says: /^Choose one to keep chatting — saved review decisions/,
    offersPlans: true,
  },
])(
  "a follow-up refused for want of a plan in $chat names that chat's plan, whichever workspace is open",
  async ({ organizationId, open, says, offersPlans }) => {
    useOrgTeamStore.setState({
      activeOrgID: open,
      personalOrgID: "org-personal",
      orgs: ORGS,
      isLoaded: true,
    });
    let waiting = [makeReview()];
    onSend.mockRejectedValue(
      new ApiError("Payment Required", 402, { detail: ORG_NEEDS_A_PLAN }),
    );
    server.use(
      getGetV2GetPendingReviewsForChatSessionMockHandler(() => waiting),
      getPostV2ProcessReviewActionMockHandler200(() => {
        waiting = [];
        return { approved_count: 1, rejected_count: 0, failed_count: 0 };
      }),
    );
    render(
      <>
        <CopilotPendingReviews
          organizationId={organizationId}
          teamId={null}
          chatSessionId="chat-1"
        />
        <Toaster />
      </>,
    );

    const [approve] = await screen.findAllByRole("button", {
      name: /^Approve/,
    });
    await userEvent.click(approve);

    expect(await screen.findByText(says)).toBeDefined();
    expect(screen.queryAllByText("See plans")).toHaveLength(
      offersPlans ? 1 : 0,
    );
  },
);

test("an agent run's queue is read from its execution", async () => {
  server.use(
    getGetV2GetPendingReviewsForExecutionMockHandler([
      makeReview({
        session_id: null,
        graph_exec_id: "exec-9",
        graph_id: "g-1",
        graph_version: 1,
        instructions: "Send Email",
      }),
    ]),
    getGetV2GetPendingReviewsForChatSessionMockHandler([
      makeReview({ instructions: "Not the run's review" }),
    ]),
  );

  render(
    <CopilotPendingReviews
      organizationId={null}
      teamId={null}
      runs={[{ graphExecId: "exec-9" }]}
    />,
  );

  expect((await screen.findAllByText("Send Email")).length).toBeGreaterThan(0);
  expect(screen.queryByText("Not the run's review")).toBeNull();
});

type Message = UIMessage<unknown, UIDataTypes, UITools>;

function toolCall(id: string, tool: string, output: string): Message {
  return {
    id,
    role: "assistant",
    parts: [
      {
        type: `tool-${tool}`,
        toolCallId: `call-${id}`,
        state: "output-available",
        input: {},
        output,
      },
    ],
  } as Message;
}

// The chat's own list, wired from the turn's messages as the chat wires it.
function ChatCards({ messages }: { messages: Message[] }) {
  return (
    <CopilotPendingReviews
      chatSessionId="chat-1"
      organizationId={null}
      teamId={null}
      pollWhileEmpty={extractReviewTargets(messages).chat}
      refetchKey={reviewRefetchKey(messages)}
    />
  );
}

test("a block review raised mid-turn shows its card without a remount, even when the chat can't read the output", async () => {
  let waiting: PendingHumanReviewModel[] = [];
  let requests = 0;
  server.use(
    http.get("*/api/review/session/chat-1", () => {
      requests++;
      return HttpResponse.json(waiting);
    }),
  );
  const turn = [toolCall("m1", "bash_exec", '{"stdout":"ok"}')];
  const { rerender } = render(<ChatCards messages={turn} />);
  // Mounting fetches the chat's cards exactly once; with no card to show and
  // nothing readable to poll for, nothing fetches again until a block run.
  await waitFor(() => expect(requests).toBe(1));
  const settled = requests;

  waiting = [
    makeReview({
      node_exec_id: "copilot-node-gmail:ab12",
      node_id: "copilot-node-gmail",
      instructions: "Gmail Send",
      payload: { to: "ada@example.com" },
    }),
  ];
  rerender(
    <ChatCards
      messages={[...turn, toolCall("m2", "run_block", "<unreadable output>")]}
    />,
  );

  expect((await screen.findAllByText("Gmail Send")).length).toBeGreaterThan(0);
  expect(requests).toBeGreaterThan(settled);
});

const RUNS = ["exec-1", "exec-2", "exec-3", "exec-4"];

// Four runs each paused on one expert's spend approval, served like the backend.
function serveSpendRuns({
  decidedElsewhere,
  holdRefetch,
}: { decidedElsewhere?: string; holdRefetch?: Promise<void> } = {}) {
  const waiting = new Set(RUNS);
  const calls = { posted: [] as string[][], heldRefetches: 0 };
  server.use(
    http.get("*/api/review/execution/:id", async ({ params }) => {
      const id = String(params.id);
      if (holdRefetch && calls.posted.length > 0 && id === RUNS[0]) {
        calls.heldRefetches++;
        await holdRefetch;
      }
      return HttpResponse.json(
        waiting.has(id)
          ? [
              makeReview({
                node_exec_id: `expert-spend:e-1:${id}`,
                node_id: "expert-spend:e-1",
                session_id: null,
                graph_exec_id: id,
                graph_id: "g-1",
                graph_version: 1,
                payload: {
                  expert: "Maria",
                  spent_credits: 300,
                  threshold_credits: 250,
                  window: "week",
                },
                instructions: "Maria needs your approval to keep spending",
                editable: false,
              }),
            ]
          : [],
      );
    }),
    // Like the real endpoint, one run's reviews per request.
    http.post("*/api/review/action", async ({ request }) => {
      const body = (await request.json()) as ReviewRequest;
      const ids = body.reviews.map((r) => r.node_exec_id);
      calls.posted.push(ids);
      const ofRuns = new Set(ids.map((id) => id.split(":").at(-1) ?? ""));
      if (ofRuns.size > 1) {
        return HttpResponse.json(
          {
            detail:
              "All reviews in a single request must belong to the same execution.",
          },
          { status: 400 },
        );
      }
      if (decidedElsewhere && ofRuns.has(decidedElsewhere)) {
        waiting.delete(decidedElsewhere);
        return HttpResponse.json(
          { detail: "Review already processed" },
          { status: 409 },
        );
      }
      for (const run of ofRuns) waiting.delete(run);
      return HttpResponse.json({
        approved_count: ids.length,
        rejected_count: 0,
        failed_count: 0,
      });
    }),
  );
  return calls;
}

function renderRuns() {
  render(
    <CopilotPendingReviews
      organizationId={null}
      teamId={null}
      runs={RUNS.map((graphExecId) => ({ graphExecId }))}
    />,
  );
}

test("every run waiting on one expert's spend approval is approved with one click", async () => {
  const calls = serveSpendRuns();
  renderRuns();

  expect(
    await screen.findByText(
      "That's past your 250 check-in. 4 tasks are ready to go.",
    ),
  ).toBeDefined();
  expect(screen.queryByText(/Auto-approve future executions/)).toBeNull();

  await userEvent.click(screen.getByRole("button", { name: "Keep going" }));

  await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1), {
    timeout: 5000,
  });
  expect(calls.posted.map((ids) => ids.length)).toEqual([1, 1, 1, 1]);
  for (const id of RUNS) {
    expect(onSend.mock.calls[0][0]).toContain(`execution_id="${id}"`);
  }
});

test("a group can't be decided again while its later runs are still unsent", async () => {
  let release = () => {};
  const holdRefetch = new Promise<void>((resolve) => {
    release = resolve;
  });
  const calls = serveSpendRuns({ holdRefetch });
  renderRuns();
  await screen.findByText(/4 tasks are ready to go/);

  await userEvent.click(screen.getByRole("button", { name: "Keep going" }));
  // The first run is decided and its list is being read again; the rest wait.
  await waitFor(() => expect(calls.heldRefetches).toBeGreaterThan(0));
  expect(calls.posted).toHaveLength(1);
  const reject = screen.getByRole("button", { name: "Cancel" });
  expect((reject as HTMLButtonElement).disabled).toBe(true);

  release();
  await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1), {
    timeout: 5000,
  });
  expect(calls.posted).toHaveLength(4);
});

test("a run decided elsewhere doesn't keep the group's other runs from being sent", async () => {
  const calls = serveSpendRuns({ decidedElsewhere: "exec-1" });
  renderRuns();
  await screen.findByText(/4 tasks are ready to go/);

  await userEvent.click(screen.getByRole("button", { name: "Keep going" }));

  await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1), {
    timeout: 5000,
  });
  expect(calls.posted).toHaveLength(4);
});
