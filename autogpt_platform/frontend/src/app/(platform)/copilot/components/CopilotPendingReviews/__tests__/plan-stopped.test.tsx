import { QueryClient } from "@tanstack/react-query";
import { act } from "@testing-library/react";
import { http, HttpResponse, type RequestHandler } from "msw";
import userEvent from "@testing-library/user-event";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";
import {
  servePlan,
  STOPPED,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import {
  getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler,
  getGetV2GetPendingReviewsForChatSessionMockHandler,
  getGetV2GetPendingReviewsForExecutionMockHandler,
  getPostV2ContinueChatWithAnsweredReviewsMockHandler,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { PendingReviewsList } from "@/components/organisms/PendingReviewsList/PendingReviewsList";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  ACME,
  OrgPlanProbe,
  PERSONAL,
} from "@/tests/integrations/org-plan-status";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { CHAT_SESSION, folder } from "../../ApprovalQueue/__tests__/fixtures";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { ChatReviews } from "../ChatReviews";
import { CopilotPendingReviews } from "../CopilotPendingReviews";

// What waits for an answer in a chat, or on a workflow's run, while Acme's plan
// has stopped: the server refuses every answer, a rejection too.

beforeEach(() => {
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    orgs: [PERSONAL, ACME],
    isLoaded: true,
  });
});

afterEach(() => {
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
});

const NOTES: Partial<Record<OrgPlanResponse["state"], string>> = {
  ended: "This waits until Acme's plan is renewed.",
  none: "This waits until Acme has a plan.",
  canceled: "This waits until Acme has a plan again.",
};

function card(id: string, name: string): PendingHumanReviewModel {
  return { ...folder(id, name), organization_id: ACME.id };
}

// A review a workflow's run waits for.
function step(
  overrides: Partial<PendingHumanReviewModel> = {},
): PendingHumanReviewModel {
  return {
    node_exec_id: "ne-1",
    node_id: "n-1",
    user_id: "u-1",
    graph_exec_id: "run-1",
    payload: { to: "x@y.com" },
    action: "Send Email",
    editable: false,
    status: "WAITING",
    created_at: new Date(),
    organization_id: ACME.id,
    ...overrides,
  };
}

const SPEND = step({
  node_exec_id: "expert-spend:e-1:run-1",
  node_id: "expert-spend:e-1",
  payload: {
    expert: "Maria",
    spent_credits: 300,
    threshold_credits: 250,
    window: "week",
  },
});

interface ChatArgs {
  waiting: PendingHumanReviewModel[];
  answered?: PendingHumanReviewModel[];
  hasPlanLine?: boolean;
}

function openChat({ waiting, answered = [], hasPlanLine }: ChatArgs) {
  server.use(
    getGetV2GetPendingReviewsForChatSessionMockHandler(waiting),
    getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler(answered),
  );
  render(
    <CopilotChatActionsProvider onSend={vi.fn()} onBackendTurn={vi.fn()}>
      <CopilotPendingReviews
        organizationId={ACME.id}
        teamId={null}
        chatSessionId={CHAT_SESSION}
        hasPlanLine={hasPlanLine}
      />
      <OrgPlanProbe />
    </CopilotChatActionsProvider>,
  );
}

function isOff(name: string) {
  return screen.getByRole("button", { name }).hasAttribute("disabled");
}

async function reasonOn(name: string) {
  const frame = screen.getByRole("button", { name }).closest("[tabindex]");
  act(() => (frame as HTMLElement).focus());
  return (await screen.findByRole("tooltip")).textContent;
}

describe("a chat's cards while the plan has stopped", () => {
  test.each(STOPPED)(
    "can't be answered while it is %s, and stay readable",
    async (state, reason) => {
      servePlan(state);
      openChat({ waiting: [card("a", "Alpha")] });

      await screen.findByRole("heading", {
        name: "Create library folder Alpha",
      });
      await waitFor(() => expect(isOff("Approve")).toBe(true));
      expect(isOff("Reject")).toBe(true);
      expect(await reasonOn("Approve")).toBe(reason);
      expect(screen.queryByText(/^This waits/)?.textContent ?? null).toBe(
        NOTES[state] ?? null,
      );
    },
  );

  test("say nothing of the plan where the message box says it", async () => {
    servePlan("none");
    openChat({ waiting: [card("a", "Alpha")], hasPlanLine: true });
    await screen.findByRole("heading", { name: "Create library folder Alpha" });
    await waitFor(() => expect(isOff("Approve")).toBe(true));
    expect(screen.queryByText(/^This waits/)).toBeNull();
  });

  test("can't be left with Close and continue either", async () => {
    servePlan("canceled");
    openChat({
      waiting: [card("b", "Beta")],
      answered: [{ ...card("a", "Alpha"), status: "APPROVED" }],
    });
    await screen.findByRole("button", { name: "Close and continue" });
    await waitFor(() => expect(isOff("Close and continue")).toBe(true));
    // Once, at the foot of the box.
    expect(screen.getAllByText(NOTES.canceled!)).toHaveLength(1);
  });

  test("share one line, and can't be rejected all at once", async () => {
    servePlan("canceled");
    openChat({ waiting: [card("a", "Alpha"), card("b", "Beta")] });
    expect(
      await screen.findByText("These wait until Acme has a plan again."),
    ).toBeDefined();
    expect(screen.queryByText(/^This waits/)).toBeNull();
    expect(screen.queryByRole("button", { name: /^Reject all/ })).toBeNull();
    expect(isOff("Approve both")).toBe(true);
    expect(isOff("Review all")).toBe(false);
  });

  test("say it once together with the other reviews of the chat", async () => {
    servePlan("canceled");
    openChat({
      waiting: [
        card("a", "Alpha"),
        step({ graph_exec_id: null, session_id: CHAT_SESSION }),
      ],
    });
    await screen.findByRole("heading", { name: "Create library folder Alpha" });
    await screen.findByText("Send Email");
    expect(
      await screen.findAllByText(/^(This waits|These wait) until Acme/),
    ).toHaveLength(1);
    expect(
      screen.getByText("These wait until Acme has a plan again."),
    ).toBeDefined();
  });

  test("fold to one line each, with one note for all of them", async () => {
    servePlan("none");
    openChat({
      waiting: ["Alpha", "Beta", "Gamma", "Delta"].map((name) =>
        card(name, name),
      ),
    });
    await screen.findByText("These wait until Acme has a plan.");
    expect(screen.queryByRole("button", { name: /^Reject all/ })).toBeNull();
    const buttons = screen
      .getAllByRole("button", { name: /^(Approve|Reject)/ })
      .filter((button) => !button.hasAttribute("disabled"));
    expect(buttons).toEqual([]);

    await userEvent.click(screen.getByRole("button", { name: "Review all" }));
    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getByText(NOTES.none!)).toBeDefined();
    expect(
      dialog.getByRole("button", { name: "Reject" }).hasAttribute("disabled"),
    ).toBe(true);
  });

  test("are answered as ever while the plan runs", async () => {
    servePlan("active");
    openChat({ waiting: [card("a", "Alpha")] });
    await screen.findByRole("heading", { name: "Create library folder Alpha" });
    await waitFor(() =>
      expect(screen.getByTestId("org-plan").textContent).toBe("active"),
    );
    expect(isOff("Approve")).toBe(false);
    expect(isOff("Reject")).toBe(false);
    expect(screen.queryByTestId("read-only-reason")).toBeNull();
  });
});

describe("a chat with cards of its own and a run's review", () => {
  interface Args {
    waiting: PendingHumanReviewModel[];
    answered?: PendingHumanReviewModel[];
    state?: OrgPlanResponse["state"];
    hasPlanLine?: boolean;
    chatSessionId?: string | null;
    handlers?: RequestHandler[];
  }

  function open({
    waiting,
    answered = [],
    state = "canceled",
    hasPlanLine = false,
    chatSessionId = CHAT_SESSION,
    handlers = [],
  }: Args) {
    servePlan(state);
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    server.use(
      ...handlers,
      getGetV2GetPendingReviewsForExecutionMockHandler([step()]),
      getGetV2GetPendingReviewsForChatSessionMockHandler(waiting),
      getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler(answered),
    );
    render(
      <CopilotChatActionsProvider onSend={vi.fn()} onBackendTurn={vi.fn()}>
        <ChatReviews
          organizationId={ACME.id}
          teamId={null}
          runs={[{ graphExecId: "run-1" }]}
          chatSessionId={chatSessionId}
          hasPlanLine={hasPlanLine}
        />
        <OrgPlanProbe />
      </CopilotChatActionsProvider>,
      { queryClient },
    );
    return queryClient;
  }

  const notes = () => screen.queryAllByText(/^(This waits|These wait) /);

  test("says once, under the last of them, what both wait for", async () => {
    open({ waiting: [card("a", "Alpha")] });
    const last = await screen.findByRole("heading", {
      name: "Create library folder Alpha",
    });
    await screen.findByText("Send Email");
    await waitFor(() =>
      expect(notes().map((note) => note.textContent)).toEqual([
        "These wait until Acme has a plan again.",
      ]),
    );
    expect(
      last.compareDocumentPosition(notes()[0]) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  test("says it under the run's review when no card waits", async () => {
    open({ waiting: [] });
    expect(await screen.findByText(NOTES.canceled!)).toBeDefined();
    expect(notes()).toHaveLength(1);
  });

  test("says it where there is no chat below", async () => {
    open({ waiting: [], chatSessionId: null });
    expect(await screen.findByText(NOTES.canceled!)).toBeDefined();
  });

  test.each([
    ["a card", [card("a", "Alpha")], "These wait until Acme has a plan again."],
    ["nothing", [], NOTES.canceled!],
    ["no answer", null, NOTES.canceled!],
  ] as const)(
    "waits for the chat's list before it says it, which brings %s",
    async (_, listed, note) => {
      let answer = () => {};
      const answered = new Promise<void>((resolve) => (answer = resolve));
      onTestFinished(() => answer());
      open({
        waiting: [],
        handlers: [
          http.get("*/api/review/session/:sessionId", async () => {
            await answered;
            return listed
              ? HttpResponse.json(listed)
              : new HttpResponse(null, { status: 500 });
          }),
        ],
      });

      await screen.findByText("Send Email");
      await waitFor(() => expect(isOff("Approve")).toBe(true));
      expect(notes()).toEqual([]);

      answer();
      await waitFor(() =>
        expect(notes().map((line) => line.textContent)).toEqual([note]),
      );
    },
  );

  test("says it while the cards are folded away, after Close and continue", async () => {
    server.use(getPostV2ContinueChatWithAnsweredReviewsMockHandler());
    const queryClient = open({
      waiting: [card("b", "Beta")],
      answered: [{ ...card("a", "Alpha"), status: "APPROVED" }],
      state: "active",
    });
    await userEvent.click(
      await screen.findByRole("button", { name: "Close and continue" }),
    );
    await screen.findByRole("button", { name: "Show waiting cards" });
    expect(notes()).toEqual([]);

    servePlan("canceled");
    await act(() => queryClient.invalidateQueries());
    await waitFor(() =>
      expect(screen.getByTestId("org-plan").textContent).toBe("canceled"),
    );
    await waitFor(() =>
      expect(notes().map((note) => note.textContent)).toEqual([
        "These wait until Acme has a plan again.",
      ]),
    );
    expect(
      screen.getByRole("button", { name: "Show waiting cards" }),
    ).toBeDefined();
  });

  test("says nothing where the message box says it", async () => {
    open({ waiting: [card("a", "Alpha")], hasPlanLine: true });
    await screen.findByText("Send Email");
    await waitFor(() =>
      expect(
        screen
          .getAllByRole("button", { name: "Approve" })
          .map((button) => button.hasAttribute("disabled")),
      ).toEqual([true, true]),
    );
    expect(notes()).toEqual([]);
  });
});

describe("a workflow's review while the plan has stopped", () => {
  test.each(STOPPED)(
    "can't be answered while it is %s",
    async (state, reason) => {
      servePlan(state);
      render(<PendingReviewsList reviews={[step()]} />);

      await waitFor(() => expect(isOff("Approve")).toBe(true));
      expect(isOff("Reject")).toBe(true);
      expect(await reasonOn("Reject")).toBe(reason);
      expect(screen.queryByText(/^This waits/)?.textContent ?? null).toBe(
        NOTES[state] ?? null,
      );
    },
  );

  test("shares one line with the others", async () => {
    servePlan("none");
    render(
      <PendingReviewsList
        reviews={[
          SPEND,
          step(),
          step({ node_exec_id: "ne-2", node_id: "n-2" }),
        ]}
      />,
    );
    expect(
      await screen.findAllByText("These wait until Acme has a plan."),
    ).toHaveLength(1);
  });

  test("says nothing more on a page that has the plan's line", async () => {
    servePlan("canceled");
    render(<PendingReviewsList reviews={[step()]} planNote={null} />);
    await waitFor(() => expect(isOff("Approve")).toBe(true));
    expect(screen.queryByText(/^This waits/)).toBeNull();
  });

  test("doesn't let an expert go on spending", async () => {
    servePlan("none");
    render(<PendingReviewsList reviews={[SPEND]} />);
    expect(await screen.findByText(NOTES.none!)).toBeDefined();
    expect(isOff("Keep going")).toBe(true);
    expect(isOff("Cancel")).toBe(true);
  });
});
