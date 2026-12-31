import React from "react";
import { getGetV2GetChatShareStateMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetV2GetOrganizationPlanMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { ChatShareStateResponse } from "@/app/api/__generated__/models/chatShareStateResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { server } from "@/mocks/mock-server";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { getUsageExperience } from "@/services/usageExperience/helpers";
import type { UsageSnapshot } from "@/services/usageExperience/useUsageExperience";
import {
  act,
  render,
  screen,
  cleanup,
  fireEvent,
  waitFor,
} from "@/tests/integrations/test-utils";
import {
  ACME,
  planStatus,
  workInAcme,
} from "@/tests/integrations/org-plan-status";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ChatContainer } from "../ChatContainer";
import { useCopilotUIStore } from "../../../store";

const mockIsUsageLimitReached = vi.fn();
const clipboardWrite = vi.fn(async (_text: string) => {});
const toast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast,
  useToast: () => ({ toast, dismiss: vi.fn() }),
}));

const ARTIFACT_A_ID = "11111111-0000-0000-0000-000000000000";
const ARTIFACT_B_ID = "22222222-0000-0000-0000-000000000000";
const SHARED_TOKEN = "33333333-0000-0000-0000-000000000000";

function makeArtifact(id: string, title = `${id}.txt`) {
  return {
    id,
    title,
    mimeType: "text/plain",
    sourceUrl: `/api/proxy/api/workspace/files/${id}/download`,
    origin: "agent" as const,
  };
}

function resetCopilotStore() {
  useCopilotUIStore.setState({
    artifactPanel: {
      isOpen: false,
      activeArtifact: null,
      history: [],
      activeTab: "files",
      lastArtifact: null,
      mode: "artifact",
      computer: null,
      isComputerOpen: false,
    },
  });
}

function mockShareState(state: Partial<ChatShareStateResponse>) {
  server.use(
    getGetV2GetChatShareStateMockHandler200(
      (): ChatShareStateResponse => ({
        is_shared: false,
        share_token: null,
        auto_share_executions: false,
        message_count: 0,
        linked_run_count: 0,
        file_count: 0,
        ...state,
      }),
    ),
  );
}

vi.mock("framer-motion", () => {
  const MOTION_PROPS = [
    "initial",
    "animate",
    "exit",
    "transition",
    "layout",
    "layoutId",
    "whileHover",
    "whileTap",
    "style",
  ];
  function makeMotion(Tag: string) {
    return React.forwardRef(function MotionComponent(
      props: Record<string, unknown>,
      ref: React.Ref<unknown>,
    ) {
      const rest: Record<string, unknown> = {};
      let children: React.ReactNode = null;
      for (const [key, value] of Object.entries(props)) {
        if (key === "children") children = value as React.ReactNode;
        else if (!MOTION_PROPS.includes(key)) rest[key] = value;
      }
      return React.createElement(Tag, { ref, ...rest }, children);
    });
  }
  return {
    LayoutGroup: ({ children }: { children: React.ReactNode }) => (
      <>{children}</>
    ),
    AnimatePresence: ({ children }: { children: React.ReactNode }) => (
      <>{children}</>
    ),
    useReducedMotion: () => false,
    motion: {
      div: makeMotion("div"),
      span: makeMotion("span"),
      button: makeMotion("button"),
    },
  };
});

vi.mock("@/app/(platform)/copilot/components/ChatInput/ChatInput", () => ({
  ChatInput: ({
    disabled,
    sendDisabled,
    placeholder,
    topStrip,
  }: {
    disabled?: boolean;
    sendDisabled?: boolean;
    placeholder?: string;
    topStrip?: React.ReactNode;
  }) => (
    <>
      {topStrip}
      <input
        data-testid="chat-input"
        disabled={disabled}
        placeholder={placeholder}
        data-send-disabled={String(!!sendDisabled)}
      />
    </>
  ),
}));

vi.mock("@/services/feature-flags/use-get-flag", () => ({
  Flag: { TASK_PROGRESS_BAR: "TASK_PROGRESS_BAR" },
  useGetFlag: () => false,
}));

vi.mock("../../ChatMessagesContainer/ChatMessagesContainer", () => ({
  ChatMessagesContainer: ({
    bottomContentPadding,
    onRetry,
    onResend,
  }: {
    bottomContentPadding?: number;
    onRetry?: () => void;
    onResend?: () => void;
  }) => (
    <div
      data-testid="chat-messages-container"
      data-bottom-padding={bottomContentPadding ?? 0}
    >
      <button type="button" onClick={onRetry}>
        Retry message
      </button>
      {onResend ? (
        <button type="button" onClick={onResend}>
          Send again
        </button>
      ) : null}
    </div>
  ),
}));

vi.mock("../../CopilotChatActionsProvider/CopilotChatActionsProvider", () => ({
  CopilotChatActionsProvider: ({ children }: { children: React.ReactNode }) => (
    <>{children}</>
  ),
}));

vi.mock("../../EmptySession/EmptySession", () => ({
  EmptySession: () => <div data-testid="empty-session" />,
}));

vi.mock("../../UsageLimits/useIsUsageLimitReached", () => ({
  useIsUsageLimitReached: () => mockIsUsageLimitReached(),
}));

vi.mock(
  "../../UsageLimits/UsageLimitReachedCard/UsageLimitReachedCard",
  () => ({
    UsageLimitReachedCard: () => <div role="alert">Usage limit reached</div>,
  }),
);

// What the server says of a member's usage where no plan is in effect.
const NEEDS_TEAM_PLAN = {
  budget: null,
  experience: { needsTeamPlan: true },
} as unknown as UsageSnapshot;

function acmePlan(state: OrgPlanResponse["state"]): OrgPlanResponse {
  const hasEnd = state === "ended" || state === "grace";
  return {
    org_id: ACME.id,
    state,
    tier: state === "none" ? null : "BUSINESS",
    ends_at: hasEnd ? new Date("2027-01-16T00:00:00Z") : null,
    full_access_until: hasEnd ? new Date("2027-01-16T00:00:00Z") : null,
    seats: null,
    seats_in_use: null,
    owner_name: "Dana",
    can_renew: false,
  };
}

function PlanKnown() {
  const { isLoading } = useOrgWork(ACME.id);
  return isLoading ? null : <p>Plan known</p>;
}

class MockResizeObserver {
  observe() {}
  disconnect() {}
  unobserve() {}
}

const baseProps = {
  createTeamId: null,
  onCreateTeamChange: vi.fn(),
  isTeamContextReady: true,
  canSelectCreateTeam: false,
  messages: [] as never[],
  status: "ready",
  error: undefined,
  sessionId: "session-123",
  isLoadingSession: false,
  isSessionError: false,
  isSessionLoaded: true,
  isCreatingSession: false,
  isReconnecting: false,
  isRestoringActiveSession: false,
  restoreStatusMessage: null,
  activeStreamStartedAt: null,
  isUserStopping: false,
  isSyncing: false,
  onCreateSession: vi.fn(),
  onSend: vi.fn(),
  onStop: vi.fn(),
  onEnqueue: vi.fn(),
  queuedMessages: [],
  isUploadingFiles: false,
  hasMoreMessages: false,
  isLoadingMore: false,
  onLoadMore: vi.fn(),
  droppedFiles: [],
  onDroppedFilesConsumed: vi.fn(),
  historicalDurations: new Map<string, number>(),
};

// A platform chat whose daily budget is out and resets: the composer offers
// Send at reset in place of the paused notice.
const sendAtResetProps = {
  chatAuthProvider: "platform",
  usage: {
    budget: {
      state: "exhausted" as const,
      window: "daily" as const,
      resetsAt: new Date("2026-10-16T00:00:00Z"),
      percentUsed: 100,
    },
    usage: undefined,
    experience: getUsageExperience(),
  },
};

describe("ChatContainer", () => {
  beforeEach(() => {
    mockIsUsageLimitReached.mockReturnValue(false);
    mockShareState({ is_shared: false });
    resetCopilotStore();
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText: clipboardWrite },
    });
    clipboardWrite.mockClear();
    vi.stubGlobal("ResizeObserver", MockResizeObserver);
  });

  afterEach(() => {
    cleanup();
    resetCopilotStore();
    vi.clearAllMocks();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  // Radix opens a tooltip on a timer and arms its Escape handler a render
  // after the tooltip appears. Run the delay on a fake clock inside act() so
  // the tooltip is fully mounted before the next interaction, however slow
  // the machine.
  async function hoverUsageTooltipTrigger(trigger: HTMLElement) {
    fireEvent.pointerMove(trigger, { pointerType: "mouse" });
    await act(async () => {
      vi.runOnlyPendingTimers();
    });
  }

  it("keeps usage tooltips hoverable and dismissible as the limit changes", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const consoleWarn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { rerender } = render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );
    const input = screen.getByTestId("chat-input");
    fireEvent.change(input, { target: { value: "Unsent draft" } });
    expect(screen.queryByRole("tooltip")).toBeNull();

    mockIsUsageLimitReached.mockReturnValue(true);
    rerender(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );
    expect(screen.getByTestId("chat-input")).toBe(input);
    expect((input as HTMLInputElement).value).toBe("Unsent draft");
    expect(screen.queryByRole("tooltip")).toBeNull();

    await hoverUsageTooltipTrigger(input.parentElement!);
    expect(screen.getByRole("tooltip")).toBeDefined();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("tooltip")).toBeNull();

    mockIsUsageLimitReached.mockReturnValue(false);
    rerender(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );
    expect(screen.queryByRole("tooltip")).toBeNull();
    expect(consoleWarn.mock.calls.flat().join(" ")).not.toMatch(
      /controlled|uncontrolled/,
    );
    consoleWarn.mockRestore();
  });

  it("opens the usage tooltip only for a hover made while the limit is reached", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    const { rerender } = render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );
    const trigger = screen.getByTestId("chat-input").parentElement!;

    // Hovering the composer before the limit is reached.
    await hoverUsageTooltipTrigger(trigger);
    fireEvent.pointerLeave(trigger, { pointerType: "mouse" });
    mockIsUsageLimitReached.mockReturnValue(true);
    rerender(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );
    expect(screen.queryByRole("tooltip")).toBeNull();

    // The limit lifting while the tooltip shows.
    await hoverUsageTooltipTrigger(trigger);
    expect(screen.getByRole("tooltip")).toBeDefined();
    mockIsUsageLimitReached.mockReturnValue(false);
    rerender(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );
    fireEvent.pointerLeave(trigger, { pointerType: "mouse" });
    mockIsUsageLimitReached.mockReturnValue(true);
    rerender(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );
    expect(screen.queryByRole("tooltip")).toBeNull();
  });

  it("doesn't pop the usage tooltip open when a turn starts after Send at reset hid it", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    mockIsUsageLimitReached.mockReturnValue(true);
    const atReset = { ...baseProps, ...sendAtResetProps };
    const { rerender } = render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...atReset}
      />,
    );
    const trigger = screen.getByTestId("chat-input").parentElement!;

    await hoverUsageTooltipTrigger(trigger);
    expect(screen.queryByRole("tooltip")).toBeNull();
    fireEvent.pointerLeave(trigger, { pointerType: "mouse" });
    // A running turn ends Send at reset while the limit still holds.
    rerender(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...atReset}
        status="streaming"
      />,
    );

    expect(screen.queryByRole("tooltip")).toBeNull();
  });

  it("doesn't reopen a usage tooltip Send at reset closed once a turn starts", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    mockIsUsageLimitReached.mockReturnValue(true);
    const { rerender } = render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );
    const trigger = screen.getByTestId("chat-input").parentElement!;
    await hoverUsageTooltipTrigger(trigger);
    expect(screen.getByRole("tooltip")).toBeDefined();

    const atReset = { ...baseProps, ...sendAtResetProps };
    rerender(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...atReset}
      />,
    );
    fireEvent.pointerLeave(trigger, { pointerType: "mouse" });
    rerender(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...atReset}
        status="streaming"
      />,
    );

    expect(screen.queryByRole("tooltip")).toBeNull();
  });

  it("keeps the draft editable while the usage notice pauses sending", () => {
    mockIsUsageLimitReached.mockReturnValue(true);
    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );
    expect(screen.getByRole("alert")).toBeDefined();
    const input = screen.getByTestId("chat-input") as HTMLInputElement;
    expect(input.disabled).toBe(false);
    expect(input.getAttribute("data-send-disabled")).toBe("true");
    fireEvent.change(input, { target: { value: "Keep this draft" } });
    expect(input.value).toBe("Keep this draft");
    expect(screen.queryByTestId("usage-limit-backdrop")).toBeNull();
  });

  it("still sends a retry while the limit pauses the composer, so the server can refuse it", () => {
    mockIsUsageLimitReached.mockReturnValue(true);
    const onSend = vi.fn();
    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
        onSend={onSend}
        messages={[
          {
            id: "question",
            role: "user",
            parts: [{ type: "text", text: "Summarize the launch notes" }],
          },
        ]}
      />,
    );
    expect(
      screen.getByTestId("chat-input").getAttribute("data-send-disabled"),
    ).toBe("true");

    fireEvent.click(screen.getByRole("button", { name: "Retry message" }));

    expect(onSend).toHaveBeenCalledWith(
      "Summarize the launch notes",
      undefined,
      undefined,
      undefined,
    );
  });

  it("offers Send again for a send no check could confirm", () => {
    const onResendUnconfirmed = vi.fn();
    render(
      <ChatContainer
        {...baseProps}
        onResendUnconfirmed={onResendUnconfirmed}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Send again" }));
    expect(onResendUnconfirmed).toHaveBeenCalledTimes(1);
  });

  it("holds Send again back while the usage limit pauses sending", () => {
    mockIsUsageLimitReached.mockReturnValue(true);
    const { rerender } = render(
      <ChatContainer {...baseProps} onResendUnconfirmed={vi.fn()} />,
    );
    expect(
      screen.getByTestId("chat-input").getAttribute("data-send-disabled"),
    ).toBe("true");
    expect(screen.queryByRole("button", { name: "Send again" })).toBeNull();

    // A send the server just refused over the limit pauses it too.
    mockIsUsageLimitReached.mockReturnValue(false);
    rerender(
      <ChatContainer
        {...baseProps}
        isUsageRefused
        onResendUnconfirmed={vi.fn()}
      />,
    );
    expect(screen.queryByRole("button", { name: "Send again" })).toBeNull();
  });

  it("holds Send again back while a new message's files upload", () => {
    const { rerender } = render(
      <ChatContainer
        {...baseProps}
        isUploadingFiles
        onResendUnconfirmed={vi.fn()}
      />,
    );
    expect(screen.queryByRole("button", { name: "Send again" })).toBeNull();

    rerender(
      <ChatContainer
        {...baseProps}
        pendingSend={{
          text: "With the report",
          attachments: [
            {
              name: "report.pdf",
              mediaType: "application/pdf",
              isUploading: true,
            },
          ],
        }}
        onResendUnconfirmed={vi.fn()}
      />,
    );
    expect(screen.queryByRole("button", { name: "Send again" })).toBeNull();
  });

  it("does not render the usage-limit backdrop while usage is still available", () => {
    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );

    expect(screen.queryByTestId("usage-limit-backdrop")).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows no usage card in an organization whose plan ended: the composer says why instead", async () => {
    // A lapsed plan's members have no usage left, which isn't the reason.
    mockIsUsageLimitReached.mockReturnValue(true);
    workInAcme(planStatus({ state: "ended" }));
    // The plan's state is held back, to see the page before it arrives.
    let answer = () => {};
    const answered = new Promise<void>((resolve) => {
      answer = resolve;
    });
    const asked = vi.fn();
    server.use(
      getGetV2GetOrganizationPlanMockHandler(async () => {
        asked();
        await answered;
        return acmePlan("ended");
      }),
    );
    render(<ChatContainer {...baseProps} sessionOrganizationId={ACME.id} />);

    try {
      // Neither before the payment setting is in nor while the state is
      // on its way.
      expect(screen.queryByRole("alert")).toBeNull();
      await waitFor(() => expect(asked).toHaveBeenCalled());
      expect(screen.queryByRole("alert")).toBeNull();
    } finally {
      answer();
    }

    const input = screen.getByTestId("chat-input") as HTMLInputElement;
    await waitFor(() => expect(input.disabled).toBe(true));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(input.placeholder).toBe(
      "Chats start again when the plan is renewed",
    );
    expect(
      screen.getByText(
        "Acme's plan ended on Jan 15. This chat is open to read, and everything is saved.",
      ),
    ).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Ask Dana to renew" }),
    ).toBeDefined();
  });

  it.each([
    [
      "none",
      "Acme has no plan yet. Chats and workflows start when it has one.",
      "Chats start when Acme has a plan",
    ],
    [
      "canceled",
      "Acme's plan was canceled. Chats and workflows start again with a new plan.",
      "Chats start again when Acme has a plan",
    ],
  ] as const)(
    "says that the plan is %s in place of the usage card",
    async (state, sentence, hint) => {
      mockIsUsageLimitReached.mockReturnValue(true);
      workInAcme(planStatus({ state: "none" }));
      server.use(getGetV2GetOrganizationPlanMockHandler(acmePlan(state)));
      render(
        <ChatContainer
          {...baseProps}
          sessionOrganizationId={ACME.id}
          usage={NEEDS_TEAM_PLAN}
        />,
      );

      expect(await screen.findByText(sentence)).toBeDefined();
      const input = screen.getByTestId("chat-input") as HTMLInputElement;
      expect(input.disabled).toBe(true);
      expect(input.placeholder).toBe(hint);
      expect(screen.queryByRole("alert")).toBeNull();
    },
  );

  it.each([
    ["none", false],
    ["canceled", false],
    ["grace", false],
    ["ended", true],
  ] as const)(
    "with a plan that is %s, a chat on the person's own AI connection is off: %s",
    async (state, isOff) => {
      mockIsUsageLimitReached.mockReturnValue(false);
      workInAcme(planStatus({ state: "none" }));
      let answered = 0;
      server.use(
        getGetV2GetOrganizationPlanMockHandler(() => {
          answered += 1;
          return acmePlan(state);
        }),
      );
      render(
        <>
          <ChatContainer
            {...baseProps}
            sessionOrganizationId={ACME.id}
            usage={NEEDS_TEAM_PLAN}
          />
          <PlanKnown />
        </>,
      );

      expect(await screen.findByText("Plan known")).toBeDefined();
      expect(answered).toBeGreaterThan(0);
      const input = screen.getByTestId("chat-input") as HTMLInputElement;
      expect(input.disabled).toBe(isOff);
      expect(screen.queryByRole("status") !== null).toBe(isOff);
    },
  );

  it("keeps the session composer disabled while expert kickoff is starting", () => {
    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
        isKickoffStarting
      />,
    );

    expect(
      (screen.getByTestId("chat-input") as HTMLInputElement).disabled,
    ).toBe(true);
  });

  it("preserves expert kickoff metadata when retrying its hidden prompt", () => {
    const onSend = vi.fn();
    const expertId = "3f8b0f7e-9f30-4a3b-a6a1-000000000001";
    const attemptToken = "attempt-1";
    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
        onSend={onSend}
        messages={[
          {
            id: "kickoff",
            role: "user",
            parts: [{ type: "text", text: "private kickoff prompt" }],
            metadata: { kind: "expert_kickoff", expertId, attemptToken },
          },
        ]}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Retry message" }));

    expect(onSend).toHaveBeenCalledWith(
      "private kickoff prompt",
      undefined,
      undefined,
      { kind: "expert_kickoff", expertId, attemptToken },
    );
  });

  it("resumes a failed turn an answered card started instead of re-sending a request", () => {
    const onSend = vi.fn();
    render(
      <ChatContainer
        {...baseProps}
        onSend={onSend}
        messages={[
          {
            id: "ask",
            role: "user",
            parts: [{ type: "text", text: "make two folders" }],
          },
          {
            id: "result",
            role: "user",
            parts: [
              {
                type: "text",
                text: "<held_call_result>made</held_call_result>",
              },
            ],
            metadata: { held_call: { review_id: "r1" } },
          },
        ]}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Retry message" }));

    expect(onSend).toHaveBeenCalledTimes(1);
    expect(onSend.mock.calls[0][0]).toBe("Continue from where you left off.");
  });

  it.each([false, true])(
    "shows an error when retrying fails (held call: %s)",
    async (isHeldCall) => {
      const failure = Promise.reject(new Error("Could not reach the server"));
      void failure.catch(() => undefined);
      const onSend = vi.fn((_message: string) => failure);
      render(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
          error={new Error("The model returned an empty response.")}
          onSend={onSend}
          messages={[
            {
              id: "failed-request",
              role: "user",
              parts: [{ type: "text", text: "Try this request" }],
              ...(isHeldCall
                ? { metadata: { held_call: { review_id: "r1" } } }
                : {}),
            },
          ]}
        />,
      );

      fireEvent.click(screen.getByRole("button", { name: "Retry message" }));

      await waitFor(() =>
        expect(toast).toHaveBeenCalledWith({
          title: "Couldn't retry message",
          description:
            "Could not reach the server — your previous message is still in the chat.",
          variant: "destructive",
        }),
      );
      expect(toast).toHaveBeenCalledTimes(1);
      expect(onSend).toHaveBeenCalledTimes(1);
      expect(onSend.mock.calls[0][0]).toBe(
        isHeldCall ? "Continue from where you left off." : "Try this request",
      );
    },
  );

  it("shows an error when retrying throws before dispatch", async () => {
    const onSend = vi.fn(() => {
      throw new Error("Could not start the request");
    });
    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
        onSend={onSend}
        messages={[
          {
            id: "failed-request",
            role: "user",
            parts: [{ type: "text", text: "Try this request" }],
          },
        ]}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Retry message" }));

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith({
        title: "Couldn't retry message",
        description:
          "Could not start the request — your previous message is still in the chat.",
        variant: "destructive",
      }),
    );
    expect(toast).toHaveBeenCalledTimes(1);
  });

  it("ignores repeated retry clicks until the attempt settles and allows retrying again after failure", async () => {
    let rejectSend: (error: Error) => void = () => {};
    const pendingSend = new Promise<void>((_resolve, reject) => {
      rejectSend = reject;
    });
    const onSend = vi
      .fn()
      .mockReturnValueOnce(pendingSend)
      .mockResolvedValue(undefined);
    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
        error={new Error("The model returned an empty response.")}
        onSend={onSend}
        messages={[
          {
            id: "failed-request",
            role: "user",
            parts: [{ type: "text", text: "Try this request" }],
          },
        ]}
      />,
    );
    const retryButton = screen.getByRole("button", { name: "Retry message" });

    fireEvent.click(retryButton);
    fireEvent.click(retryButton);

    expect(onSend).toHaveBeenCalledTimes(1);

    await act(async () => rejectSend(new Error("Could not reach the server")));
    await waitFor(() => expect(toast).toHaveBeenCalledTimes(1));

    fireEvent.click(retryButton);

    expect(onSend).toHaveBeenCalledTimes(2);
    expect(onSend.mock.calls[1][0]).toBe("Try this request");
  });

  it("does not render the shared-chat notice for unshared chats", async () => {
    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );

    await waitFor(() => {
      expect(screen.queryByText("This chat is shared")).toBeNull();
    });
  });

  it("renders the shared-chat notice for chats the user has shared", async () => {
    mockShareState({ is_shared: true, share_token: SHARED_TOKEN });

    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );

    expect(await screen.findByText("This chat is shared")).toBeDefined();
    expect(screen.getByRole("button", { name: /copy link/i })).toBeDefined();
  });

  it("copies the shared-chat link from the owner notice", async () => {
    mockShareState({ is_shared: true, share_token: SHARED_TOKEN });

    render(
      <ChatContainer
        {...{
          createTeamId: null,
          onCreateTeamChange: () => {},
          isTeamContextReady: true,
          canSelectCreateTeam: false,
        }}
        {...baseProps}
      />,
    );

    fireEvent.click(await screen.findByRole("button", { name: /copy link/i }));

    await waitFor(() => {
      expect(clipboardWrite).toHaveBeenCalledTimes(1);
    });
    expect(clipboardWrite.mock.calls[0][0]).toMatch(
      new RegExp(`/share/chat/${SHARED_TOKEN}$`),
    );
    expect(
      await screen.findByRole("button", { name: /copied/i }),
    ).toBeDefined();
  });

  describe("auto-open artifact panel behavior", () => {
    // The chat column itself runs full width; the reading-width cap lives on
    // the message list and the composer, so anchor the check on the composer.
    function expectChatColumnIsCapped() {
      expect(screen.getByTestId("chat-input").closest(".max-w-3xl")).not.toBe(
        null,
      );
    }

    it("does not auto-open the artifact panel on initial render", () => {
      render(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
        />,
      );

      expect(useCopilotUIStore.getState().artifactPanel.isOpen).toBe(false);
      expectChatColumnIsCapped();
    });

    it("does not auto-open when rerendering within the same session", () => {
      const { rerender } = render(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
        />,
      );
      rerender(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
        />,
      );

      expect(useCopilotUIStore.getState().artifactPanel.isOpen).toBe(false);
      expectChatColumnIsCapped();
    });

    it("clears the artifact preview when sessionId changes", () => {
      useCopilotUIStore
        .getState()
        .openArtifact(makeArtifact(ARTIFACT_A_ID, "a.txt"));
      useCopilotUIStore
        .getState()
        .openArtifact(makeArtifact(ARTIFACT_B_ID, "b.txt"));

      const { rerender } = render(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
          sessionId="s1"
        />,
      );

      // The preview drawer is driven by activeArtifact, not `isOpen`.
      expect(
        useCopilotUIStore.getState().artifactPanel.activeArtifact?.id,
      ).toBe(ARTIFACT_B_ID);

      rerender(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
          sessionId="s2"
        />,
      );

      // `isOpen` is shared with ContextPanel and intentionally left alone
      // on session switches; the drawer hides via activeArtifact being null.
      const panel = useCopilotUIStore.getState().artifactPanel;
      expect(panel.activeArtifact).toBeNull();
      expect(panel.history).toEqual([]);
      expectChatColumnIsCapped();
    });

    it("does not carry a stale back stack into the next session", () => {
      useCopilotUIStore
        .getState()
        .openArtifact(makeArtifact(ARTIFACT_A_ID, "a.txt"));
      useCopilotUIStore
        .getState()
        .openArtifact(makeArtifact(ARTIFACT_B_ID, "b.txt"));

      const { rerender } = render(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
          sessionId="s1"
        />,
      );
      rerender(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
          sessionId="s2"
        />,
      );

      useCopilotUIStore.getState().openArtifact(makeArtifact("c", "c.txt"));

      const panel = useCopilotUIStore.getState().artifactPanel;
      expect(panel.activeArtifact?.id).toBe("c");
      expect(panel.history).toEqual([]);
    });

    it("clears artifact preview on unmount so nav-away cannot resurrect it (SECRT-2254)", () => {
      useCopilotUIStore
        .getState()
        .openArtifact(makeArtifact(ARTIFACT_A_ID, "a.txt"));
      expect(
        useCopilotUIStore.getState().artifactPanel.activeArtifact?.id,
      ).toBe(ARTIFACT_A_ID);

      const { unmount } = render(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
        />,
      );
      unmount();

      // The drawer's visibility is gated on activeArtifact, so clearing it
      // is what prevents a resurrection on nav-away. `isOpen` belongs to
      // ContextPanel and must not be flipped here.
      const panel = useCopilotUIStore.getState().artifactPanel;
      expect(panel.activeArtifact).toBeNull();
      expect(panel.history).toEqual([]);
    });

    it("does not re-open a panel whose store state is stale on fresh mount (SECRT-2220)", () => {
      useCopilotUIStore.setState({
        artifactPanel: {
          isOpen: true,
          activeArtifact: makeArtifact(ARTIFACT_A_ID, "stale.txt"),
          history: [],
          activeTab: "files",
          lastArtifact: null,
          mode: "artifact",
          computer: null,
          isComputerOpen: false,
        },
      });

      const { unmount } = render(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
        />,
      );
      unmount();

      render(
        <ChatContainer
          {...{
            createTeamId: null,
            onCreateTeamChange: () => {},
            isTeamContextReady: true,
            canSelectCreateTeam: false,
          }}
          {...baseProps}
        />,
      );

      // The drawer is gated on activeArtifact — clearing it is enough to
      // suppress the stale preview. `isOpen` is owned by ContextPanel and
      // is no longer flipped by the unmount cleanup.
      expect(
        useCopilotUIStore.getState().artifactPanel.activeArtifact,
      ).toBeNull();
      expectChatColumnIsCapped();
    });
  });
});
