import { resetCopilotChatRegistry } from "@/app/(platform)/copilot/copilotChatRegistry";
import { useCopilotStreamStore } from "@/app/(platform)/copilot/copilotStreamStore";
import {
  forgetInterviewSessions,
  isRememberedInterviewSession,
} from "@/app/(platform)/copilot/components/ChatMessagesContainer/InterviewSurfaceContext";
import {
  getFinalizeBrainDumpMockHandler200,
  getGetOnboardingInterviewDetailsMockHandler200,
  getStartOnboardingInterviewMockHandler200,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump.msw";
import {
  getGetV2GetPendingMessagesMockHandler200,
  getGetV2GetSessionMockHandler200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getListChatTasksMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";
import type { SessionDetailResponse } from "@/app/api/__generated__/models/sessionDetailResponse";
import { getGetExperimentsGetExperimentAssignmentMockHandler } from "@/app/api/__generated__/endpoints/experiments/experiments.msw";
import { Experiment } from "@/app/api/__generated__/models/experiment";
import { FrontendFlag } from "@/app/api/__generated__/models/frontendFlag";
import { taskView } from "@/app/(platform)/copilot/components/ChatTasks/__tests__/fixtures";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { capturePostHogEvent } from "@/services/analytics/posthog-capture";
import {
  assistantTextChunks,
  createStreamHold,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse, type JsonBodyType, ws } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import OnboardingPage from "../page";
import { readLocalProgress } from "../progress";
import { InterviewEnding } from "../steps/InterviewStep/components/Endings/InterviewEnding";
import { useInterviewStep } from "../steps/InterviewStep/useInterviewStep";
import { useOnboardingWizardStore } from "../store";
import { INTERVIEW_FLAG_WAIT_MS } from "../useOnboardingLayout";
import { makeProgress } from "./progress-fixture";

const BACKEND = "http://localhost:18006";
const USER_ID = "interview-user";
const SESSION_ID = "interview-session-1";
const INTRO_PATH_KEY = "autogpt:onboarding-intro-path";
const GREETING = "Hi, I'm Otto, an AI. What do you do?";
const KICKOFF = "The user has opened the onboarding interview. Start it now.";

// The stage is read for a moment after each turn; shortened here so a test
// waits on the read itself, not on the clock.
vi.mock("../steps/InterviewStep/helpers", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../steps/InterviewStep/helpers")>()),
  STAGE_READ_INTERVAL_MS: 50,
  STAGE_READ_WINDOW_MS: 400,
  FINISH_RETRY_MS: 20,
  FINISH_WAIT_MS: 2_000,
}));

vi.mock("@/services/environment", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: {
      ...actual.environment,
      isLocal: () => false,
      getAGPTServerBaseUrl: () => BACKEND,
    },
  };
});

vi.mock("@/app/(platform)/copilot/helpers", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/app/(platform)/copilot/helpers")
  >()),
  getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
}));

vi.mock("@/lib/auth/actions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test-token" }),
}));

vi.mock("posthog-js", () => ({
  default: { capture: vi.fn() },
}));

vi.mock("@/services/analytics/posthog-capture", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/analytics/posthog-capture")
  >()),
  capturePostHogEvent: vi.fn(),
}));

const motionPreference = vi.hoisted(() => ({ reduced: false }));

vi.mock("framer-motion", async (importOriginal) => ({
  ...(await importOriginal<typeof import("framer-motion")>()),
  useReducedMotion: () => motionPreference.reduced,
}));

vi.mock("@/components/atoms/SwapFade/SwapFade", () => ({
  SwapFade: function SwapFade({
    children,
    className,
  }: {
    children: ReactNode;
    className?: string;
  }) {
    return <div className={className}>{children}</div>;
  },
}));

vi.mock("../steps/BrainDumpStep/recordingStore", () => ({
  isIndexedDBAvailable: () => false,
  partId: (recordingId: string, partIndex: number) =>
    `${recordingId}:${partIndex}`,
  savePart: async () => undefined,
  markPartUploaded: async () => undefined,
  getParts: async () => [],
  saveMeta: async () => undefined,
  getMeta: async () => null,
  getMetaById: async () => null,
  clearRecording: async () => undefined,
  clearSkippedRecordings: async () => undefined,
}));

vi.mock("../steps/RoleStep", () => ({
  RoleStep: () => <div data-testid="step-role" />,
}));
vi.mock("../steps/SubscriptionStep/PlanTrialStep", () => ({
  PlanTrialStep: () => <div data-testid="step-plan" />,
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => new URLSearchParams("step=interview"),
  usePathname: () => "/onboarding",
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    isLoggedIn: true,
    isUserLoading: false,
    user: { id: USER_ID, email: "interview@example.com", user_metadata: {} },
    refreshSession: vi.fn(() => Promise.resolve({ user: null })),
  }),
}));

// The step each save of the wizard's progress put the person on.
const savedSteps = vi.hoisted(() => [] as string[]);

vi.mock("@/app/api/__generated__/endpoints/onboarding/onboarding", () => ({
  getV1OnboardingState: () =>
    Promise.resolve({
      status: 200,
      data: {
        userId: USER_ID,
        completedSteps: [],
        wizardRevision: 0,
        wizardProgress: makeProgress({
          currentStep: "interview",
          completedSteps: ["team", "autopilot", "role"],
        }),
      },
    }),
  getV1CheckIfOnboardingIsCompleted: () =>
    Promise.resolve({ status: 200, data: false }),
  patchV1UpdateOnboardingState: (body: {
    wizardProgress: { currentStep: string };
  }) => {
    savedSteps.push(body.wizardProgress.currentStep);
    return Promise.resolve({
      status: 200,
      data: { userId: USER_ID, wizardRevision: 1 },
    });
  },
  postV1CompleteOnboardingStep: () => Promise.resolve({ status: 200 }),
  postV1SubmitOnboardingProfile: () => Promise.resolve({ status: 200 }),
}));

vi.mock("@/app/api/__generated__/endpoints/credits/credits", () => ({
  getGetSubscriptionStatusQueryKey: () => ["/api/credits/subscription"],
  useGetSubscriptionStatus: (opts: {
    query: { select: (res: { status: number; data: unknown }) => unknown };
  }) => ({
    data: opts.query.select({ status: 200, data: { tier: "NO_TIER" } }),
    isLoading: false,
  }),
}));

vi.mock("@/app/api/helpers", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/app/api/helpers")>()),
  resolveResponse: (p: Promise<{ data: unknown }>) => p.then((r) => r.data),
}));

let flags: Record<string, boolean> = {};
// While set, the page reads the interview flag's status from the flag service
// as it does in the app, so a test can hold the service's answer.
let readsFlagService = false;
vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  function servedFlagStatus(flag: string) {
    return { enabled: flags[flag] ?? false, ready: true, answered: true };
  }
  return {
    ...actual,
    useGetFlag: (flag: string) => flags[flag] ?? false,
    get useFlagStatus() {
      return readsFlagService ? actual.useFlagStatus : servedFlagStatus;
    },
  };
});

type SessionMessages = NonNullable<SessionDetailResponse["messages"]>;

function row(
  sequence: number,
  role: "user" | "assistant",
  content: string,
  metadata: Record<string, unknown> | null = null,
): SessionMessages[number] {
  return {
    id: `db-${sequence}`,
    role,
    content,
    tool_call_id: null,
    tool_calls: null,
    sequence,
    duration_ms: null,
    created_at: `2026-11-09T00:${String(sequence).padStart(2, "0")}:00Z`,
    metadata,
  };
}

const KICKOFF_ROW = row(1, "user", KICKOFF, {
  hidden: true,
  kind: "onboarding_interview_kickoff",
});
const GREETING_ROW = row(2, "assistant", GREETING);
const ANSWER_ROW = row(3, "user", "I run a bakery with five staff.");
const SUMMARY =
  "So your team starts on the order emails in Gmail. Is that right?";
const SUMMARY_ROW = row(4, "assistant", SUMMARY);

/** The interview as the server holds it; tests move it along. */
interface ServerInterview {
  messages: SessionMessages;
  stage: string | null;
  activeTurn: string | null;
  ending?: string | null;
  firstTask?: string | null;
}

/** What one call to the finish route answers. */
interface FinishAnswer {
  status: number;
  body?: JsonBodyType;
  networkError?: boolean;
}

const HANDED_OFF: FinishAnswer = {
  status: 200,
  body: { status: "transcribed", input_mode: "typed" },
};

let serverInterview: ServerInterview;
let streamBodies: string[];
let pendingBodies: string[];
let finishCalls: number;
let finishBodies: string[];
let finishAnswers: FinishAnswer[];
let skipBodies: unknown[];
let stageReads: number;
let replyHold: ReturnType<typeof createStreamHold> | null;

function session(): SessionDetailResponse {
  return {
    id: SESSION_ID,
    created_at: "2026-11-09T00:00:00Z",
    updated_at: "2026-11-09T00:00:00Z",
    user_id: USER_ID,
    chat_status: serverInterview.activeTurn ? "running" : "idle",
    messages: serverInterview.messages,
    has_more_messages: false,
    oldest_sequence: null,
    active_stream: serverInterview.activeTurn
      ? {
          turn_id: serverInterview.activeTurn,
          last_message_id: "0-0",
          started_at: "2026-11-09T00:01:00Z",
        }
      : null,
    metadata: {
      dry_run: false,
      builder_graph_id: null,
      kind: "onboarding_interview",
      onboarding_interview_stage: serverInterview.stage,
      onboarding_interview_ending: serverInterview.ending ?? null,
      onboarding_interview_first_task: serverInterview.firstTask ?? null,
    },
    expert_id: null,
    background_pending: false,
  };
}

/** The chat's server side: each turn is written to the interview's rows as
 *  the backend writes it, and Otto's reply may move the stage. */
function interviewHandlers({
  replyText = "Nice. Where does your week go?",
  stageAfterReply,
}: {
  replyText?: string;
  stageAfterReply?: string;
} = {}) {
  return [
    getGetV2GetSessionMockHandler200((info) => {
      // The step reads the stage alone, one row, after each turn.
      if (new URL(info.request.url).searchParams.get("limit") === "1") {
        stageReads += 1;
      }
      return session();
    }),
    getGetV2GetPendingMessagesMockHandler200({ messages: [], count: 0 }),
    http.get(
      `${BACKEND}/api/chat/sessions/${SESSION_ID}/stream`,
      ({ request }) => {
        serverInterview = {
          ...serverInterview,
          messages: [KICKOFF_ROW, GREETING_ROW],
          activeTurn: null,
        };
        return streamSseResponse(
          assistantTextChunks(GREETING, { messageId: "greeting" }),
          { abortSignal: request.signal },
        );
      },
    ),
    http.post(
      `${BACKEND}/api/chat/sessions/${SESSION_ID}/stream`,
      async ({ request }) => {
        const body = await request.clone().text();
        streamBodies.push(body);
        const said = (JSON.parse(body) as { message?: string }).message ?? "";
        const next = serverInterview.messages.length + 1;
        serverInterview = {
          ...serverInterview,
          messages: [
            ...serverInterview.messages,
            row(next, "user", said),
            row(next + 1, "assistant", replyText),
          ],
          stage: stageAfterReply ?? serverInterview.stage,
        };
        return streamSseResponse(assistantTextChunks(replyText), {
          abortSignal: request.signal,
          hold: replyHold?.hold,
        });
      },
    ),
    http.post(
      `${BACKEND}/api/chat/sessions/${SESSION_ID}/messages/pending`,
      async ({ request }) => {
        pendingBodies.push(await request.clone().text());
        return HttpResponse.json({
          buffer_length: pendingBodies.length,
          max_buffer_length: 10,
          turn_in_flight: true,
        });
      },
    ),
    http.post(
      "/api/proxy/api/onboarding/brain-dump/interview/finish",
      async ({ request }) => {
        finishCalls += 1;
        finishBodies.push(await request.text());
        const answer = finishAnswers.shift() ?? HANDED_OFF;
        if (answer.networkError) return HttpResponse.error();
        if (answer.status === 200) serverInterview.stage = "handed_off";
        return HttpResponse.json(answer.body ?? {}, { status: answer.status });
      },
    ),
    getFinalizeBrainDumpMockHandler200(async (info) => {
      skipBodies.push(await info.request.json());
      return { status: "completed", input_mode: "skipped" };
    }),
  ];
}

function startsWith(response: {
  session_id: string;
  turn_id: string | null;
  stage: string | null;
}) {
  server.use(getStartOnboardingInterviewMockHandler200(response));
}

function startFailsWith(
  status: number,
  body: { detail: string | Record<string, unknown> },
) {
  server.use(
    http.post("/api/proxy/api/onboarding/brain-dump/interview", () =>
      HttpResponse.json(body, { status }),
    ),
  );
}

// Whether *first* comes before *second* in the page.
function precedes(first: Node, second: Node) {
  return Boolean(
    first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING,
  );
}

// The profile's slot under *label*: its label, value and button.
function slotOf(panel: HTMLElement, label: string) {
  const term = within(panel).getByText(label);
  return term.closest("[data-changed]") as HTMLElement;
}

async function sendAnswer(text: string) {
  const user = userEvent.setup();
  const input = await screen.findByPlaceholderText("Type your answer…");
  await waitFor(() => expect(input).toHaveProperty("disabled", false));
  await user.type(input, text);
  await user.keyboard("{Enter}");
}

function expectPlanStep() {
  return waitFor(() => expect(screen.getByTestId("step-plan")).toBeDefined());
}

/** An interview Otto has wrapped up and closed, as start answers it. */
function returnsClosed(stage: "closed" | "handed_off" = "closed") {
  serverInterview = {
    messages: [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW, SUMMARY_ROW],
    stage,
    activeTurn: null,
  };
  startsWith({ session_id: SESSION_ID, turn_id: null, stage });
  server.use(...interviewHandlers());
}

// The window's width, as the step reads it to pick the typed ending.
function setScreenWidth(width: number) {
  act(() => {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      writable: true,
      value: width,
    });
    window.dispatchEvent(new Event("resize"));
  });
}

const PHONE_WIDTH = 390;
const DESKTOP_WIDTH = 1280;

async function clickMeetYourTeam() {
  await userEvent
    .setup()
    .click(await screen.findByRole("button", { name: "Meet your team" }));
}

const backendSocket = ws.link("ws://localhost:8001/ws");

beforeEach(() => {
  flags = { [FrontendFlag.ONBOARDING_INTERVIEW]: true };
  readsFlagService = false;
  motionPreference.reduced = false;
  savedSteps.length = 0;
  serverInterview = {
    messages: [KICKOFF_ROW, GREETING_ROW],
    stage: null,
    activeTurn: null,
  };
  streamBodies = [];
  pendingBodies = [];
  finishBodies = [];
  finishCalls = 0;
  finishAnswers = [];
  skipBodies = [];
  stageReads = 0;
  replyHold = null;
  vi.mocked(capturePostHogEvent).mockClear();
  server.use(
    backendSocket.addEventListener("connection", () => {}),
    // Nothing heard unless a test says otherwise.
    getGetOnboardingInterviewDetailsMockHandler200({ details: null }),
  );
  useAuthStore.setState({
    user: { id: USER_ID, email: "interview@example.com", user_metadata: {} },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  useOnboardingWizardStore.getState().reset();
  // Every test talks to the same interview session; its chat must not carry
  // over from the test before.
  resetCopilotChatRegistry();
  useCopilotStreamStore.getState().resetAll();
  localStorage.clear();
  sessionStorage.clear();
  setScreenWidth(DESKTOP_WIDTH);
});

afterEach(() => {
  cleanup();
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

/** A task as the server would list it for the interview's chat, were it
 *  ever read there. */
function interviewTask() {
  return taskView({
    id: "task-interview",
    title: "What does your team do?",
    status: "NEEDS_YOU",
    live_status: "NEEDS_YOU",
    origin: "WAITING",
    session_id: SESSION_ID,
    start_message_id: null,
    start_sequence: null,
  });
}

const GOODBYE = "Thanks! Your team starts on the order emails first.";
const NEXT_QUESTION = "Nice. Where does your week go?";

describe("onboarding interview", () => {
  it("streams Otto's greeting first and takes the person's answer", async () => {
    serverInterview = {
      messages: [KICKOFF_ROW],
      stage: null,
      activeTurn: "turn-greeting",
    };
    startsWith({
      session_id: SESSION_ID,
      turn_id: "turn-greeting",
      stage: null,
    });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    // The kickoff the server wrote is not something the person said.
    expect(screen.queryByText(KICKOFF)).toBeNull();

    await sendAnswer("I run a bakery with five staff.");

    expect(await screen.findByText(NEXT_QUESTION)).toBeDefined();
    expect(streamBodies.join()).toContain("I run a bakery with five staff.");
  });

  it("with tasks on, reads no tasks and draws no task card in the interview", async () => {
    flags = {
      [FrontendFlag.ONBOARDING_INTERVIEW]: true,
      [FrontendFlag.EXPERT_TASKS]: true,
    };
    const taskReads: string[] = [];
    server.use(
      getListChatTasksMockHandler((info) => {
        taskReads.push(new URL(info.request.url).pathname);
        return {
          tasks: [interviewTask()],
          pointers: [],
          email_reachable: true,
        };
      }),
    );
    serverInterview = {
      messages: [KICKOFF_ROW],
      stage: null,
      activeTurn: "turn-greeting",
    };
    startsWith({
      session_id: SESSION_ID,
      turn_id: "turn-greeting",
      stage: null,
    });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    await sendAnswer("I run a bakery with five staff.");
    expect(await screen.findByText(NEXT_QUESTION)).toBeDefined();

    expect(taskReads).toEqual([]);
    expect(screen.queryByTestId("expert-task-card")).toBeNull();
    expect(screen.queryByTestId("task-ask-pointer")).toBeNull();
  });

  it("lets the copilot page know the session is an interview before reading it", async () => {
    forgetInterviewSessions();
    serverInterview = {
      messages: [KICKOFF_ROW],
      stage: null,
      activeTurn: "turn-greeting",
    };
    startsWith({
      session_id: SESSION_ID,
      turn_id: "turn-greeting",
      stage: null,
    });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(isRememberedInterviewSession(SESSION_ID)).toBe(true);
    expect(isRememberedInterviewSession("another-session")).toBe(false);
    forgetInterviewSessions();
  });

  it("offers no way to add a file to an answer, which carries text alone", async () => {
    serverInterview = {
      messages: [KICKOFF_ROW],
      stage: null,
      activeTurn: "turn-greeting",
    };
    startsWith({
      session_id: SESSION_ID,
      turn_id: "turn-greeting",
      stage: null,
    });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    const input = await screen.findByPlaceholderText("Type your answer…");
    await waitFor(() => expect(input).toHaveProperty("disabled", false));
    expect(
      screen.queryByRole("button", { name: "Add files and more" }),
    ).toBeNull();

    const notes = new File(["notes"], "notes.txt", { type: "text/plain" });
    fireEvent.paste(input, { clipboardData: { files: [notes] } });

    expect(
      screen.queryByRole("button", { name: "Remove notes.txt" }),
    ).toBeNull();
  });

  it("floats no name chip over the transcript, whose heading already names Otto", async () => {
    serverInterview = {
      messages: [KICKOFF_ROW],
      stage: null,
      activeTurn: "turn-greeting",
    };
    startsWith({
      session_id: SESSION_ID,
      turn_id: "turn-greeting",
      stage: null,
    });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(screen.queryByTestId("expert-thread-header")).toBeNull();
  });

  it("keeps the typed transcript and the composer out of session replay", async () => {
    serverInterview = {
      messages: [KICKOFF_ROW],
      stage: null,
      activeTurn: "turn-greeting",
    };
    startsWith({
      session_id: SESSION_ID,
      turn_id: "turn-greeting",
      stage: null,
    });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    const region = screen.getByRole("region", { name: "Interview with Otto" });
    expect(region.classList.contains("ph-no-capture")).toBe(true);
    expect(region.contains(screen.getByRole("textbox"))).toBe(true);
  });

  it("gives the composer's place to Meet your team once the interview closes, keeping the goodbye", async () => {
    serverInterview.messages = [
      KICKOFF_ROW,
      GREETING_ROW,
      ANSWER_ROW,
      SUMMARY_ROW,
    ];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(
      ...interviewHandlers({
        replyText: GOODBYE,
        // Otto's end signal closes the interview inside the goodbye turn.
        stageAfterReply: "closed",
      }),
    );
    // The goodbye is written, and the turn has not ended yet.
    replyHold = createStreamHold(5);

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");

    expect(await screen.findByText(GOODBYE)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();

    replyHold.release();
    const meet = await screen.findByRole("button", { name: "Meet your team" });

    expect(screen.getByText(GOODBYE)).toBeDefined();
    expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();
    // Skip is for an open interview.
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();

    await userEvent.setup().click(meet);

    await expectPlanStep();
    expect(finishCalls).toBe(1);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
  });

  it("shows Meet your team straight away for an interview already handed off", async () => {
    returnsClosed("handed_off");

    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();
    expect(await screen.findByText(SUMMARY)).toBeDefined();
  });

  it("offers Meet your experts instead where organizations are on", async () => {
    flags[FrontendFlag.SHOW_ORG_SETTINGS] = true;
    returnsClosed("handed_off");

    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Meet your experts" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
  });

  it("hides I'm done while Otto replies and offers it again once the turn ends with no close", async () => {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());
    replyHold = createStreamHold(5);

    render(<OnboardingPage />);
    expect(
      await screen.findByRole("button", { name: "I'm done" }),
    ).toBeDefined();

    await sendAnswer("Mostly answering order emails.");
    expect(await screen.findByText(NEXT_QUESTION)).toBeDefined();
    expect(screen.queryByRole("button", { name: "I'm done" })).toBeNull();
    const readsBeforeTheTurnEnded = stageReads;

    replyHold.release();

    // Offered as soon as the turn is over, with no wait on the stage reads.
    expect(
      await screen.findByRole("button", { name: "I'm done" }),
    ).toBeDefined();
    // The stage is still read after the turn, and finds no end.
    await waitFor(() =>
      expect(stageReads).toBeGreaterThan(readsBeforeTheTurnEnded),
    );
    expect(screen.getByPlaceholderText("Type your answer…")).toBeDefined();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
  });

  it("offers Skip again only once Otto's reply ends, so a reply that closes the interview is never skipped over", async () => {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());
    replyHold = createStreamHold(5);

    render(<OnboardingPage />);
    expect(
      await screen.findByRole("button", { name: "Skip for now" }),
    ).toBeDefined();

    await sendAnswer("I run a bakery.");
    expect(await screen.findByText(NEXT_QUESTION)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();

    replyHold.release();

    expect(
      await screen.findByRole("button", { name: "Skip for now" }),
    ).toBeDefined();
  });

  it("queues a message sent while Otto is still replying", async () => {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());
    replyHold = createStreamHold(5);

    render(<OnboardingPage />);
    await sendAnswer("I run a bakery.");
    expect(await screen.findByText(NEXT_QUESTION)).toBeDefined();

    await sendAnswer("We have five staff.");

    await waitFor(() => expect(pendingBodies).toHaveLength(1));
    expect(pendingBodies[0]).toContain("We have five staff.");
    expect(streamBodies).toHaveLength(1);
    replyHold.release();
  });

  it("ends the interview on I'm done with nothing sent, and moves on as path A from its ending", async () => {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await user.click(await screen.findByRole("button", { name: "I'm done" }));

    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    const meet = await within(chat).findByRole("button", {
      name: "Meet your team",
    });
    // The interview is still open on the server, so the way back into it
    // shows where a closed one offers a start-over.
    expect(
      within(chat).getByRole("button", { name: "Keep going" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Start over" })).toBeNull();
    expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
    expect(screen.queryByRole("button", { name: "I'm done" })).toBeNull();
    expect(finishCalls).toBe(0);

    await user.click(meet);

    await expectPlanStep();
    expect(finishCalls).toBe(1);
    // Nothing says the profile was confirmed: only "That's me" does.
    expect(finishBodies).toEqual([""]);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
  });

  it("goes back into the same conversation on Keep going after I'm done, with nothing sent", async () => {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await user.click(await screen.findByRole("button", { name: "I'm done" }));
    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    await within(chat).findByRole("button", { name: "Meet your team" });
    await user.click(within(chat).getByRole("button", { name: "Keep going" }));

    expect(
      await screen.findByPlaceholderText("Type your answer…"),
    ).toBeDefined();
    expect(
      within(chat).getByText("I run a bakery with five staff."),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "I'm done" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Keep going" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
    expect(finishCalls).toBe(0);
    expect(streamBodies).toEqual([]);

    // Asking again ends it here again, and going on finishes it once.
    await user.click(screen.getByRole("button", { name: "I'm done" }));
    await user.click(
      await within(chat).findByRole("button", { name: "Meet your team" }),
    );

    await expectPlanStep();
    expect(finishCalls).toBe(1);
  });

  it("does not offer I'm done before the person has answered", async () => {
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(screen.queryByRole("button", { name: "I'm done" })).toBeNull();
  });

  it("returns to a finished interview as its transcript and the finish button, with nothing finished until the click", async () => {
    returnsClosed();

    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(await screen.findByText(SUMMARY)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
    expect(finishCalls).toBe(0);

    await clickMeetYourTeam();

    await expectPlanStep();
    expect(finishCalls).toBe(1);
  });

  it("goes Back from the plan step to the finished interview, and Back again to the role step", async () => {
    returnsClosed();
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await clickMeetYourTeam();
    await expectPlanStep();

    startsWith({ session_id: SESSION_ID, turn_id: null, stage: "handed_off" });
    await user.click(screen.getByRole("button", { name: "Back" }));

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(await screen.findByText(SUMMARY)).toBeDefined();
    expect(finishCalls).toBe(1);

    await user.click(screen.getByRole("button", { name: "Back" }));

    expect(await screen.findByTestId("step-role")).toBeDefined();
  });

  it.each([["insufficient_content"], ["no_usable_speech"]])(
    "moves on as path B, with no skipped take, when the judge rules %s",
    async (code) => {
      returnsClosed();
      finishAnswers = [
        {
          status: 200,
          body: { status: "failed", input_mode: "typed", error_code: code },
        },
      ];

      render(<OnboardingPage />);
      await clickMeetYourTeam();

      await expectPlanStep();
      expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("B");
      expect(skipBodies).toEqual([]);
    },
  );

  it("moves on as path A when a newer take owns the row", async () => {
    returnsClosed();
    finishAnswers = [
      {
        status: 200,
        body: {
          status: "failed",
          input_mode: "typed",
          error_code: "superseded",
        },
      },
    ];

    render(<OnboardingPage />);
    await clickMeetYourTeam();

    await expectPlanStep();
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
  });

  it.each([["quality_check_unavailable"], ["something_else"], [null]])(
    "stays with Try again when the pipeline never ruled (%s), and the next click finishes again",
    async (code) => {
      returnsClosed();
      finishAnswers = [
        {
          status: 200,
          body: { status: "failed", input_mode: "typed", error_code: code },
        },
        HANDED_OFF,
      ];

      render(<OnboardingPage />);
      await clickMeetYourTeam();

      expect(
        await screen.findByText("That didn't go through. Try again."),
      ).toBeDefined();
      expect(screen.queryByTestId("step-plan")).toBeNull();
      expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBeNull();

      await clickMeetYourTeam();

      await expectPlanStep();
      expect(finishCalls).toBe(2);
      expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
    },
  );

  it("says how long to wait when the finish is turned away by the budget", async () => {
    returnsClosed();
    finishAnswers = [
      {
        status: 429,
        body: {
          detail: {
            message: "You have made several personalization attempts.",
            retry_after_seconds: 1200,
          },
        },
      },
    ];

    render(<OnboardingPage />);
    await clickMeetYourTeam();

    expect(
      await screen.findByText(
        "You've tried a few times already. Your progress is saved; try again in 20 minutes.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByTestId("step-plan")).toBeNull();
  });

  it.each([
    ["the service is down", { status: 503, body: { detail: "Unavailable" } }],
    ["the request never gets an answer", { status: 0, networkError: true }],
  ])("stays with Try again when %s", async (_name, answer: FinishAnswer) => {
    returnsClosed();
    finishAnswers = [answer];

    render(<OnboardingPage />);
    await clickMeetYourTeam();

    expect(
      await screen.findByText("That didn't go through. Try again."),
    ).toBeDefined();
    expect(screen.queryByTestId("step-plan")).toBeNull();
  });

  it("shows Try again when the start is refused with a 409", async () => {
    server.use(...interviewHandlers());
    startFailsWith(409, { detail: "turn_in_progress" });

    render(<OnboardingPage />);

    expect(
      await screen.findByText("We couldn't start your interview. Try again."),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Try again" })).toBeDefined();
    expect(finishCalls).toBe(0);
  });

  it("says how long to wait when the interview's turn budget is spent", async () => {
    server.use(...interviewHandlers());
    startFailsWith(429, {
      detail: {
        message: "You have sent a lot of messages in a short time.",
        retry_after_seconds: 1200,
      },
    });

    render(<OnboardingPage />);

    expect(
      await screen.findByText(
        "You've sent a lot of messages in a short time. Your progress is saved; try again in 20 minutes.",
      ),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Try again" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Skip for now" })).toBeDefined();
  });

  it("starts again from Try again once the interview is back", async () => {
    server.use(...interviewHandlers());
    startFailsWith(503, {
      detail: "The interview is temporarily unavailable.",
    });

    render(<OnboardingPage />);
    const retry = await screen.findByRole("button", { name: "Try again" });
    expect(screen.getByText(/Otto can't chat right now/)).toBeDefined();
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });

    await userEvent.setup().click(retry);

    expect(await screen.findByText(GREETING)).toBeDefined();
  });

  it("keeps Skip as today's skip: path B, with nothing handed off", async () => {
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);
    await screen.findByText(GREETING);
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Skip for now" }));

    await expectPlanStep();
    await waitFor(() =>
      expect(skipBodies).toEqual([
        expect.objectContaining({ input_mode: "skipped" }),
      ]),
    );
    expect(finishCalls).toBe(0);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("B");
  });

  it("does nothing on skip once the interview is over", async () => {
    returnsClosed();
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const { result } = renderHook(() => useInterviewStep(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={queryClient}>
          {children}
        </QueryClientProvider>
      ),
    });
    await waitFor(() => expect(result.current.isOver).toBe(true));
    const stepBefore = useOnboardingWizardStore.getState().currentStep;

    await act(async () => {
      await result.current.skip();
    });

    expect(useOnboardingWizardStore.getState().currentStep).toBe(stepBefore);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBeNull();
    expect(skipBodies).toEqual([]);
    expect(finishCalls).toBe(0);
  });

  it("shows Meet your team when a message is refused because the interview is over", async () => {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    // The first handler that matches answers, so the refusal goes first.
    server.use(
      http.post(`${BACKEND}/api/chat/sessions/${SESSION_ID}/stream`, () =>
        HttpResponse.json(
          { detail: "onboarding_interview_closed" },
          { status: 409 },
        ),
      ),
      ...interviewHandlers(),
    );

    render(<OnboardingPage />);
    await sendAnswer("One more thing.");

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
  });

  it("keeps the brain dump while the interview flag is off", async () => {
    flags = {};
    let starts = 0;
    server.use(
      http.post("/api/proxy/api/onboarding/brain-dump/interview", () => {
        starts += 1;
        return HttpResponse.json({});
      }),
    );

    render(<OnboardingPage />);

    expect(await screen.findByText("Talk to me about your work")).toBeDefined();
    expect(screen.queryByText("Tell Otto about your work")).toBeNull();
    expect(starts).toBe(0);
  });
});

describe("onboarding interview, by the person's arm of its experiment", () => {
  function servesArm(variant: string | null) {
    const reads = { count: 0 };
    server.use(
      getGetExperimentsGetExperimentAssignmentMockHandler(() => {
        reads.count += 1;
        return variant === null
          ? null
          : {
              experiment_key: Experiment.ONBOARDING_INTERVIEW,
              variant,
              source: "backend",
              assigned_at: new Date("2026-12-01T00:00:00Z"),
            };
      }),
    );
    return reads;
  }

  it("keeps the brain dump for a person on the control arm, starting no interview", async () => {
    const reads = servesArm("control");
    let starts = 0;
    server.use(
      http.post("/api/proxy/api/onboarding/brain-dump/interview", () => {
        starts += 1;
        return HttpResponse.json({});
      }),
    );

    render(<OnboardingPage />);

    expect(await screen.findByText("Talk to me about your work")).toBeDefined();
    expect(screen.queryByText("Tell Otto about your work")).toBeNull();
    expect(starts).toBe(0);
    expect(reads.count).toBe(1);
  });

  it("opens the interview for a person on the interview arm", async () => {
    servesArm("interview");
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);

    expect(await screen.findByText("Tell Otto about your work")).toBeDefined();
  });

  it("reads no arm while the interview flag is off", async () => {
    flags = {};
    const reads = servesArm("interview");

    render(<OnboardingPage />);

    expect(await screen.findByText("Talk to me about your work")).toBeDefined();
    expect(reads.count).toBe(0);
  });
});

describe("onboarding interview, with a slow flag service", () => {
  // The flag service answers the interview flag on, once the test lets it.
  function holdFlagService() {
    let answer = () => undefined as void;
    const answered = new Promise<void>((resolve) => {
      answer = resolve;
    });
    server.use(
      http.get("*/api/feature-flags", async () => {
        await answered;
        return HttpResponse.json({
          configured: true,
          flags: { [FrontendFlag.ONBOARDING_INTERVIEW]: true },
        });
      }),
    );
    return answer;
  }

  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    readsFlagService = true;
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it.each([
    // Past the flag's own 5 s timeout.
    [5_500],
    // Just under onboarding's own wait.
    [9_500],
  ])(
    "waits for the flag's answer at %d ms, and opens the interview the person saved",
    async (answeredAtMs) => {
      expect(answeredAtMs).toBeLessThan(INTERVIEW_FLAG_WAIT_MS);
      const answer = holdFlagService();
      render(<OnboardingPage />);

      await act(() => vi.advanceTimersByTimeAsync(answeredAtMs));
      expect(screen.queryByText("Talk to me about your work")).toBeNull();
      expect(screen.queryByText("Tell Otto about your work")).toBeNull();

      act(() => answer());

      expect(
        await screen.findByText("Tell Otto about your work"),
      ).toBeDefined();
      await act(() => vi.advanceTimersByTimeAsync(1_000));
      expect(savedSteps).not.toContain("painPoints");
    },
  );

  it("goes on with the brain dump for this visit once the flag has not answered in time, and saves the step it showed", async () => {
    const answer = holdFlagService();
    render(<OnboardingPage />);

    await act(() => vi.advanceTimersByTimeAsync(INTERVIEW_FLAG_WAIT_MS + 500));

    expect(await screen.findByText("Talk to me about your work")).toBeDefined();
    await act(() => vi.advanceTimersByTimeAsync(1_000));
    // The server records which reply step a person was shown from the step
    // the wizard saves, so a visit on the brain dump never saves the
    // interview's name; the next load still resumes on either step.
    expect(savedSteps).toContain("painPoints");
    expect(savedSteps).not.toContain("interview");
    expect(readLocalProgress(USER_ID)?.progress.currentStep).toBe("painPoints");
    act(() => answer());
  });
});

describe("onboarding interview: the ending screens", () => {
  function closedOnArm(ending: string | null) {
    returnsClosed();
    serverInterview = { ...serverInterview, ending };
  }

  it("ends an interview on an arm this code dropped as Default does", async () => {
    closedOnArm("09-first-task");

    render(<OnboardingPage />);

    await clickMeetYourTeam();
    await expectPlanStep();
    expect(finishBodies).toEqual([""]);
  });

  it("sends only the screen's ending with a start, and names no ending on screen", async () => {
    localStorage.setItem(
      "autogpt:onboarding-ending-pick:text",
      "06-coverage-ring",
    );
    closedOnArm("06-coverage-ring");
    const startBodies: string[] = [];
    server.use(
      http.post(
        "/api/proxy/api/onboarding/brain-dump/interview",
        async ({ request }) => {
          startBodies.push(await request.text());
          return HttpResponse.json({
            session_id: SESSION_ID,
            turn_id: null,
            stage: "closed",
          });
        },
      ),
    );

    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(JSON.parse(startBodies[0])).toEqual({
      screen_ending: "02-profile-card",
    });
    expect(screen.queryByText(/tester pick/)).toBeNull();
    expect(screen.queryByText("Ending (testers)")).toBeNull();
  });

  it("ends a profile-card interview on the card read from it", async () => {
    closedOnArm("02-profile-card");
    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({
        details: { business: "Fernbrook Gardens", tools: ["QuickBooks"] },
      }),
    );

    render(<OnboardingPage />);

    const confirm = await screen.findByRole("button", { name: "That's me" });
    expect(
      screen
        .getByRole("region", { name: "Your profile" })
        .classList.contains("ph-no-capture"),
    ).toBe(true);
    await userEvent.setup().click(confirm);
    await expectPlanStep();
    expect(finishBodies).toEqual(['{"confirmed":true}']);
  });

  const CARD_DETAILS: InterviewDetails = {
    business: "Fernbrook Gardens",
    team: "a crew of six",
  };

  // An interview open on screen that Otto's goodbye closes, on the card.
  function closesOnTheCard(details: InterviewDetails = CARD_DETAILS) {
    serverInterview = {
      messages: [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW, SUMMARY_ROW],
      stage: null,
      activeTurn: null,
      ending: "02-profile-card",
    };
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(
      ...interviewHandlers({
        replyText: GOODBYE,
        // Closed and handed off as the goodbye turn ends.
        stageAfterReply: "handed_off",
      }),
      getGetOnboardingInterviewDetailsMockHandler200({ details }),
    );
  }

  async function editTheTeam(user: ReturnType<typeof userEvent.setup>) {
    await user.click(
      await screen.findByRole("button", { name: "Edit who you work with" }),
    );
    const team = screen.getByRole("textbox", { name: "Who you work with" });
    await user.clear(team);
    await user.type(team, "just me");
  }

  it("keeps a card that closed on screen editable, and sends its edits as a correction that waits out the build", async () => {
    closesOnTheCard();
    finishAnswers = [
      { status: 409, body: { detail: { code: "take_not_ready" } } },
    ];
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await editTheTeam(user);
    expect(screen.queryByText("Here's what Otto has")).toBeNull();
    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    const corrections =
      "Not right: Who you work with: a crew of six\nAlso: Who you work with: just me";
    const profile = {
      work: "Fernbrook Gardens",
      customers: "",
      team: "just me",
      time: "",
      tools: "",
    };
    expect(finishBodies.map((body) => JSON.parse(body))).toEqual([
      { corrections, profile, confirmed: true },
      { corrections, profile, confirmed: true },
    ]);
  });

  it("goes on with no correction when the card that closed on screen is right", async () => {
    closesOnTheCard();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(finishBodies).toEqual(['{"confirmed":true}']);
  });

  it("shows who the work is for apart from who they work with, in five fixed slots", async () => {
    closesOnTheCard({ ...CARD_DETAILS, customers: "local homeowners" });

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");

    const card = await screen.findByRole("region", { name: "Your profile" });
    await within(card).findByText("local homeowners");
    const labels = within(card)
      .getAllByRole("term")
      .map((term) => term.textContent);
    expect(labels).toEqual([
      "Your work",
      "Your customers",
      "Who you work with",
      "What eats your time",
      "Your tools",
    ]);
    expect(within(card).getByText("a crew of six")).toBeDefined();
  });

  it("opens a phone on a card of all five rows, offering Add on the customers row the interview never heard", async () => {
    setScreenWidth(PHONE_WIDTH);
    closedOnArm("02-profile-card");
    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({ details: CARD_DETAILS }),
    );

    render(<OnboardingPage />);

    await screen.findByText("Is this you?");
    const card = screen.getByRole("region", { name: "Your profile" });
    expect(within(card).getByText("a crew of six")).toBeDefined();
    expect(within(card).getAllByRole("term")).toHaveLength(5);
    const customers = slotOf(card, "Your customers");
    expect(within(customers).getByText("Not yet")).toBeDefined();
    expect(
      within(customers).getByRole("button", { name: "Add your customers" }),
    ).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "That's me" }),
    ).toBeDefined();
  });

  it("moves a card row's value under its new label when a later read moves it", () => {
    const ending = (details: InterviewDetails) => (
      <InterviewEnding
        data={{ details }}
        isLeaving={false}
        onConfirm={vi.fn()}
        fallback={null}
      />
    );
    const { rerender } = render(
      ending({ business: "Fernbrook Gardens", customers: "garden centres" }),
    );
    const card = screen.getByRole("region", { name: "Your profile" });
    expect(
      within(slotOf(card, "Your customers")).getByText("garden centres"),
    ).toBeDefined();

    rerender(ending({ business: "Fernbrook Gardens", team: "garden centres" }));

    const moved = screen.getByRole("region", { name: "Your profile" });
    expect(
      within(slotOf(moved, "Your customers")).getByText("Not yet"),
    ).toBeDefined();
    expect(
      within(slotOf(moved, "Who you work with")).getByText("garden centres"),
    ).toBeDefined();
  });

  it("sends an edit of the customers row as a correction under its label", async () => {
    closesOnTheCard({ ...CARD_DETAILS, customers: "local homeowners" });
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Edit your customers" }),
    );
    const customers = screen.getByRole("textbox", { name: "Your customers" });
    await user.clear(customers);
    await user.type(customers, "garden centres");
    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(finishBodies.map((body) => JSON.parse(body))).toEqual([
      {
        confirmed: true,
        corrections:
          "Not right: Your customers: local homeowners\nAlso: Your customers: garden centres",
        profile: {
          work: "Fernbrook Gardens",
          customers: "garden centres",
          team: "a crew of six",
          time: "",
          tools: "",
        },
      },
    ]);
  });

  it("offers going on without the edits when their correction is refused, and does", async () => {
    closesOnTheCard();
    finishAnswers = [
      { status: 429, body: { detail: "Too many", retry_after_seconds: 600 } },
    ];
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await editTheTeam(user);
    await user.click(screen.getByRole("button", { name: "That's me" }));

    expect(await screen.findByRole("alert")).toBeDefined();
    expect(screen.getByRole("button", { name: "That's me" })).toBeDefined();
    await user.click(
      screen.getByRole("button", { name: "Continue without my changes" }),
    );

    await expectPlanStep();
    expect(finishBodies.at(-1)).toBe("");
  });

  it("offers no ending picker on an open interview", async () => {
    serverInterview = {
      messages: [KICKOFF_ROW, GREETING_ROW],
      stage: null,
      activeTurn: null,
    };
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(screen.queryByText("Ending (testers)")).toBeNull();
  });
});

describe("onboarding interview: starting over", () => {
  const SECOND_SESSION_ID = "interview-session-2";
  const DETAILS: InterviewDetails = {
    business: "Fernbrook Gardens",
    role: "owner",
    team: "a crew of six",
    time_sinks: ["quotes"],
    tools: ["QuickBooks"],
    topics: ["work", "team"],
  };

  // The start answers the interview that is over, then, asked to start
  // over, a fresh one with Otto's greeting; every start's body is kept.
  function startsOverInto(startBodies: string[]) {
    server.use(
      http.post(
        "/api/proxy/api/onboarding/brain-dump/interview",
        async ({ request }) => {
          const body = await request.text();
          startBodies.push(body);
          if (body.includes("start_over")) {
            serverInterview = {
              messages: [KICKOFF_ROW, GREETING_ROW],
              stage: null,
              activeTurn: null,
            };
            return HttpResponse.json({
              session_id: SECOND_SESSION_ID,
              turn_id: null,
              stage: null,
            });
          }
          return HttpResponse.json({
            session_id: SESSION_ID,
            turn_id: null,
            stage: serverInterview.stage,
          });
        },
      ),
    );
  }

  it("offers Start over under Meet your team, opening the ways in place and closing them on Never mind", async () => {
    returnsClosed();
    const user = userEvent.setup();

    render(<OnboardingPage />);

    await user.click(await screen.findByRole("button", { name: "Start over" }));
    const ways = screen.getByRole("group", { name: "Start over" });
    expect(ways.textContent).toContain(
      "Your plan is rebuilt from the new conversation.",
    );
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();
    // No call is on offer while voice is off for the person.
    expect(screen.queryByRole("button", { name: "Call again" })).toBeNull();
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();

    await user.click(screen.getByRole("button", { name: "Never mind" }));

    expect(screen.queryByRole("group", { name: "Start over" })).toBeNull();
    expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();
    expect(finishCalls).toBe(0);
  });

  it("says nothing is replaced when the person never answered", async () => {
    returnsClosed();
    serverInterview = {
      ...serverInterview,
      messages: [KICKOFF_ROW, GREETING_ROW],
    };
    const user = userEvent.setup();

    render(<OnboardingPage />);

    await user.click(await screen.findByRole("button", { name: "Start over" }));
    expect(
      screen.getByRole("group", { name: "Start over" }).textContent,
    ).not.toContain("Your plan is rebuilt from the new conversation.");
  });

  it("opens a fresh typed interview from Type instead, asking the server to start over", async () => {
    returnsClosed();
    const startBodies: string[] = [];
    startsOverInto(startBodies);
    const user = userEvent.setup();

    render(<OnboardingPage />);

    await user.click(await screen.findByRole("button", { name: "Start over" }));
    await user.click(screen.getByRole("button", { name: "Type instead" }));

    expect(
      await screen.findByPlaceholderText("Type your answer…"),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
    expect(startBodies.map((body) => JSON.parse(body))).toEqual([
      { screen_ending: "02-profile-card" },
      {
        screen_ending: "02-profile-card",
        start_over: true,
        start_over_from: SESSION_ID,
      },
    ]);
    expect(finishCalls).toBe(0);
  });

  it("reads a started-over interview's own details, never the earlier interview's", async () => {
    returnsClosed();
    serverInterview = { ...serverInterview, ending: "02-profile-card" };
    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({
        details: { business: "Fernbrook Gardens" },
      }),
    );
    startsOverInto([]);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await screen.findByText("Fernbrook Gardens");
    await user.click(await screen.findByRole("button", { name: "Start over" }));
    await user.click(screen.getByRole("button", { name: "Type instead" }));
    await screen.findByPlaceholderText("Type your answer…");
    expect(screen.queryByText("Fernbrook Gardens")).toBeNull();

    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({
        details: { business: "Maple Street Bakery" },
      }),
    );
    await sendAnswer("I run Maple Street Bakery.");

    expect(await screen.findByText("Maple Street Bakery")).toBeDefined();
    expect(screen.queryByText("Fernbrook Gardens")).toBeNull();
  });

  it.each([
    [
      429,
      "You've sent a lot of messages in a short time. Your progress is saved; try again in 10 minutes.",
    ],
    [
      503,
      "Otto can't chat right now. Your progress is saved; try again in 10 minutes.",
    ],
  ])(
    "keeps the ending, with why, when the server refuses a start-over (%i), and offers no Skip",
    async (status, why) => {
      returnsClosed();
      const startBodies: string[] = [];
      server.use(
        http.post(
          "/api/proxy/api/onboarding/brain-dump/interview",
          async ({ request }) => {
            const body = await request.text();
            startBodies.push(body);
            if (body.includes("start_over")) {
              return HttpResponse.json(
                { detail: { message: "later", retry_after_seconds: 600 } },
                { status },
              );
            }
            return HttpResponse.json({
              session_id: SESSION_ID,
              turn_id: null,
              stage: "closed",
            });
          },
        ),
      );
      const user = userEvent.setup();

      render(<OnboardingPage />);

      await user.click(
        await screen.findByRole("button", { name: "Start over" }),
      );
      await user.click(screen.getByRole("button", { name: "Type instead" }));

      expect((await screen.findByRole("alert")).textContent).toBe(why);
      expect(
        screen.getByRole("button", { name: "Meet your team" }),
      ).toBeDefined();
      expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
      expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();
      expect(JSON.parse(startBodies[1])).toEqual({
        screen_ending: "02-profile-card",
        start_over: true,
        start_over_from: SESSION_ID,
      });
      expect(finishCalls).toBe(0);
    },
  );

  it("offers Start over under Meet your team on a phone too", async () => {
    setScreenWidth(PHONE_WIDTH);
    returnsClosed();

    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();
  });

  it.each([
    ["a wide screen", DESKTOP_WIDTH, "02-profile-card"],
    ["a phone", PHONE_WIDTH, "06-coverage-ring"],
  ])(
    "returns on %s to a handed-off interview with no corrections left read-only, and goes on with Continue sending nothing again",
    async (_screen, width, arm) => {
      const heading = "Here's what Otto has";
      const shown = "Fernbrook Gardens, owner";
      setScreenWidth(width);
      returnsClosed("handed_off");
      serverInterview = { ...serverInterview, ending: arm };
      server.use(
        getGetOnboardingInterviewDetailsMockHandler200({ details: DETAILS }),
      );

      render(<OnboardingPage />);

      const region = await screen.findByRole("region", { name: heading });
      expect(region.classList.contains("ph-no-capture")).toBe(true);
      expect(screen.getByText(shown)).toBeDefined();
      expect(screen.queryByRole("button", { name: "That's me" })).toBeNull();
      expect(screen.queryByRole("button", { name: /^Edit / })).toBeNull();
      expect(screen.queryByRole("textbox")).toBeNull();
      expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();

      await userEvent
        .setup()
        .click(screen.getByRole("button", { name: "Continue" }));

      await expectPlanStep();
      expect(finishBodies).toEqual([""]);
    },
  );

  it("falls back to Meet your team when a handed-off card's details cannot be read", async () => {
    returnsClosed("handed_off");
    serverInterview = { ...serverInterview, ending: "02-profile-card" };
    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({ details: null }),
    );

    render(<OnboardingPage />);

    await clickMeetYourTeam();
    await expectPlanStep();
    expect(finishBodies).toEqual([""]);
  });
});

describe("onboarding interview: the screen decides the typed ending", () => {
  const HEARD: InterviewDetails = {
    business: "Juniper Print Shop",
    topics: ["work", "team"],
  };

  // An open interview with Otto's greeting written; every start's body is
  // kept.
  function opensKeepingStarts(startBodies: unknown[]) {
    serverInterview = {
      messages: [KICKOFF_ROW, GREETING_ROW],
      stage: null,
      activeTurn: null,
    };
    server.use(
      ...interviewHandlers(),
      getGetOnboardingInterviewDetailsMockHandler200({ details: HEARD }),
      http.post(
        "/api/proxy/api/onboarding/brain-dump/interview",
        async ({ request }) => {
          startBodies.push(JSON.parse(await request.text()));
          return HttpResponse.json({
            session_id: SESSION_ID,
            turn_id: null,
            stage: null,
          });
        },
      ),
    );
  }

  it.each([
    [PHONE_WIDTH, "06-coverage-ring"],
    [1023, "06-coverage-ring"],
    [1024, "02-profile-card"],
    [DESKTOP_WIDTH, "02-profile-card"],
  ])("tells the server a %i px screen shows %s", async (width, ending) => {
    setScreenWidth(width);
    const startBodies: unknown[] = [];
    opensKeepingStarts(startBodies);

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(startBodies).toEqual([{ screen_ending: ending }]);
  });

  it("reads what Otto heard for every typed interview, with no picker", async () => {
    opensKeepingStarts([]);

    render(<OnboardingPage />);
    await sendAnswer("I run Juniper Print Shop.");

    const card = await screen.findByRole("region", { name: "Your profile" });
    expect(await within(card).findByText("Juniper Print Shop")).toBeDefined();
  });

  it("counts the topics covered on a phone, with no picker", async () => {
    setScreenWidth(PHONE_WIDTH);
    opensKeepingStarts([]);

    render(<OnboardingPage />);
    await sendAnswer("I run Juniper Print Shop.");

    expect(
      await screen.findByRole("group", { name: "2 of 5 topics covered" }),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Your profile" })).toBeNull();
  });

  it("follows the screen across 1024 px mid-interview and tells the server the new ending", async () => {
    const startBodies: unknown[] = [];
    opensKeepingStarts(startBodies);

    render(<OnboardingPage />);
    await sendAnswer("I run Juniper Print Shop.");
    await screen.findByRole("region", { name: "Your profile" });

    setScreenWidth(PHONE_WIDTH);

    expect(
      await screen.findByRole("group", { name: "2 of 5 topics covered" }),
    ).toBeDefined();
    await waitFor(() =>
      expect(startBodies).toEqual([
        { screen_ending: "02-profile-card" },
        { screen_ending: "06-coverage-ring" },
      ]),
    );

    setScreenWidth(800);
    setScreenWidth(DESKTOP_WIDTH);

    await waitFor(() => expect(startBodies).toHaveLength(3));
    expect(startBodies[2]).toEqual({ screen_ending: "02-profile-card" });
  });

  it.each([
    ["narrow to wide and back", PHONE_WIDTH, DESKTOP_WIDTH],
    ["wide to narrow and back", DESKTOP_WIDTH, PHONE_WIDTH],
  ])(
    "keeps what the person is typing when the screen crosses 1024 px, %s",
    async (_case, from, to) => {
      setScreenWidth(from);
      opensKeepingStarts([]);
      const user = userEvent.setup();

      render(<OnboardingPage />);
      expect(await screen.findByText(GREETING)).toBeDefined();
      const input = await screen.findByPlaceholderText("Type your answer…");
      await waitFor(() => expect(input).toHaveProperty("disabled", false));
      await user.type(input, "We print wedding invites");

      setScreenWidth(to);
      await waitFor(() =>
        expect(
          screen.queryByRole("region", { name: "Your profile" }) === null,
        ).toBe(to === PHONE_WIDTH),
      );
      expect(screen.getByPlaceholderText("Type your answer…")).toBe(input);
      setScreenWidth(from);
      await waitFor(() =>
        expect(
          screen.queryByRole("region", { name: "Your profile" }) === null,
        ).toBe(from === PHONE_WIDTH),
      );

      const after = screen.getByPlaceholderText("Type your answer…");
      expect(after).toBe(input);
      expect((after as HTMLTextAreaElement).value).toBe(
        "We print wedding invites",
      );
    },
  );

  it("sends nothing again when the screen changes size without crossing 1024 px", async () => {
    const startBodies: unknown[] = [];
    opensKeepingStarts(startBodies);

    render(<OnboardingPage />);
    expect(await screen.findByText(GREETING)).toBeDefined();
    setScreenWidth(1100);
    setScreenWidth(1500);

    await sendAnswer("I run Juniper Print Shop.");
    await screen.findByRole("region", { name: "Your profile" });
    expect(startBodies).toHaveLength(1);
  });
});

describe("onboarding interview: the meter on a phone", () => {
  function opensOnAPhone(details: InterviewDetails | null) {
    setScreenWidth(PHONE_WIDTH);
    serverInterview = {
      messages: [KICKOFF_ROW, GREETING_ROW],
      stage: null,
      activeTurn: null,
    };
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(
      ...interviewHandlers(),
      getGetOnboardingInterviewDetailsMockHandler200({ details }),
    );
  }

  function closesOnAPhone(details: InterviewDetails) {
    setScreenWidth(PHONE_WIDTH);
    returnsClosed();
    server.use(getGetOnboardingInterviewDetailsMockHandler200({ details }));
  }

  it("sits above the text box with what is left, and offers I'm done only once the person has answered", async () => {
    opensOnAPhone({ topics: ["work"] });

    render(<OnboardingPage />);

    const chat = await screen.findByRole("region", {
      name: "Interview with Otto",
    });
    const empty = await within(chat).findByRole("group", {
      name: "0 of 5 topics covered",
    });
    expect(empty.textContent).toContain("5 to go");
    expect(within(empty).queryByRole("button")).toBeNull();
    expect(empty.querySelectorAll('[data-filled="true"]')).toHaveLength(0);

    await sendAnswer("I run a bakery.");

    const meter = await within(chat).findByRole("group", {
      name: "1 of 5 topics covered",
    });
    expect(meter.textContent).toContain("4 to go");
    expect(meter.querySelectorAll('[data-filled="true"]')).toHaveLength(1);
    expect(
      await within(meter).findByRole("button", { name: "I'm done" }),
    ).toBeDefined();
    // The meter's link is the only way to finish while the interview runs.
    expect(screen.getAllByRole("button", { name: "I'm done" })).toHaveLength(1);
    expect(screen.queryByRole("region", { name: "Your profile" })).toBeNull();
  });

  it("styles I'm done as the primary button once all five topics are covered", async () => {
    opensOnAPhone({ topics: ["work"] });

    render(<OnboardingPage />);
    await sendAnswer("I run a bakery.");
    const partly = await screen.findByRole("button", { name: "I'm done" });
    expect(partly.className).not.toContain("bg-action");

    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({
        details: { topics: ["work", "team", "week", "first_task", "tools"] },
      }),
    );
    await sendAnswer("And that's everything.");

    const meter = await screen.findByRole("group", {
      name: "5 of 5 topics covered",
    });
    const done = within(meter).getByRole("button", { name: "I'm done" });
    expect(done.className).toContain("bg-action");
  });

  it("shows no message footer in the typed interview: no time, copy, feedback or read aloud", async () => {
    opensOnAPhone({ topics: ["work"] });

    render(<OnboardingPage />);
    await sendAnswer("I run a bakery.");
    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    await within(chat).findByText("Nice. Where does your week go?");

    expect(within(chat).queryByTestId("turn-end-line")).toBeNull();
    expect(within(chat).queryByRole("button", { name: /copy/i })).toBeNull();
    expect(
      within(chat).queryByRole("button", { name: /good response|helpful/i }),
    ).toBeNull();
    expect(
      within(chat).queryByRole("button", { name: /read aloud/i }),
    ).toBeNull();
  });

  it("hides the step's heading on a phone once the typed chat shows, keeping it for screen readers", async () => {
    opensOnAPhone(null);

    render(<OnboardingPage />);
    await screen.findByRole("region", { name: "Interview with Otto" });

    const heading = screen.getByText("Tell Otto about your work");
    expect(heading.parentElement?.className).toContain("max-lg:sr-only");
  });

  it("keeps the heading on screen while the interview is starting", async () => {
    setScreenWidth(PHONE_WIDTH);
    server.use(
      http.post(
        "/api/proxy/api/onboarding/brain-dump/interview",
        () => new Promise(() => {}),
      ),
    );

    render(<OnboardingPage />);

    await screen.findByText("Starting your interview…");
    const heading = screen.getByText("Tell Otto about your work");
    expect(heading.parentElement?.className).not.toContain("sr-only");
  });

  it("ends without the meter, on Meet your team and Start over, when no row was heard", async () => {
    closesOnAPhone({ topics: ["work", "team", "week", "first_task", "tools"] });
    const user = userEvent.setup();

    render(<OnboardingPage />);

    const chat = await screen.findByRole("region", {
      name: "Interview with Otto",
    });
    const meet = await within(chat).findByRole("button", {
      name: "Meet your team",
    });
    expect(
      within(chat).getByRole("button", { name: "Start over" }),
    ).toBeDefined();
    expect(screen.queryByRole("group", { name: /topics covered$/ })).toBeNull();
    expect(screen.queryByRole("region", { name: "Your profile" })).toBeNull();
    expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();

    await user.click(meet);

    await expectPlanStep();
    expect(finishBodies).toEqual([""]);
  });

  it("opens Start over's ways under the chat and closes them on Never mind", async () => {
    closesOnAPhone({ topics: ["work"] });
    const user = userEvent.setup();

    render(<OnboardingPage />);

    await user.click(await screen.findByRole("button", { name: "Start over" }));
    expect(screen.getByRole("group", { name: "Start over" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Start over" })).toBeNull();
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();

    await user.click(screen.getByRole("button", { name: "Never mind" }));

    expect(screen.queryByRole("group", { name: "Start over" })).toBeNull();
    expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();
  });

  it("shows a refused start-over's reason in its ways under the chat", async () => {
    closesOnAPhone({ topics: ["work"] });
    server.use(
      http.post(
        "/api/proxy/api/onboarding/brain-dump/interview",
        async ({ request }) => {
          const body = await request.text();
          if (body.includes("start_over")) {
            return HttpResponse.json(
              { detail: { message: "later", retry_after_seconds: 600 } },
              { status: 429 },
            );
          }
          return HttpResponse.json({
            session_id: SESSION_ID,
            turn_id: null,
            stage: "closed",
          });
        },
      ),
    );
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await user.click(await screen.findByRole("button", { name: "Start over" }));
    await user.click(screen.getByRole("button", { name: "Type instead" }));

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("try again in 10 minutes");
    expect(
      within(screen.getByRole("group", { name: "Start over" })).getByRole(
        "alert",
      ),
    ).toBe(alert);
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
  });
});

describe("onboarding interview: the panel beside the chat on a wide screen", () => {
  function opensWithReads(reads: (InterviewDetails | null)[]) {
    serverInterview = {
      messages: [KICKOFF_ROW, GREETING_ROW],
      stage: null,
      activeTurn: null,
    };
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    let read = 0;
    server.use(
      ...interviewHandlers(),
      getGetOnboardingInterviewDetailsMockHandler200(() => {
        const details = reads[Math.min(read, reads.length - 1)];
        read += 1;
        return { details };
      }),
    );
  }

  // An interview Otto's goodbye closes on screen, with what was heard.
  function closesBeside(details: InterviewDetails | null) {
    serverInterview = {
      messages: [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW, SUMMARY_ROW],
      stage: null,
      activeTurn: null,
    };
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(
      ...interviewHandlers({
        replyText: GOODBYE,
        stageAfterReply: "handed_off",
      }),
      getGetOnboardingInterviewDetailsMockHandler200({ details }),
    );
  }

  it("shows five empty slots beside the chat before any answer", async () => {
    opensWithReads([null]);

    render(<OnboardingPage />);

    const panel = await screen.findByRole("region", { name: "Your profile" });
    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    expect(chat.contains(panel)).toBe(false);
    expect(within(panel).getByText("What Otto has heard so far")).toBeDefined();
    // Each empty row shows only its label; "Not yet" is for screen readers.
    const empty = within(panel).getAllByText("Not yet");
    expect(empty).toHaveLength(5);
    empty.forEach((line) =>
      expect(line.closest("dd")?.className).toContain("sr-only"),
    );
    expect(
      within(panel)
        .getAllByRole("term")
        .map((term) => term.textContent),
    ).toEqual([
      "Your work",
      "Your customers",
      "Who you work with",
      "What eats your time",
      "Your tools",
    ]);
    expect(within(panel).queryByRole("button")).toBeNull();
  });

  it("marks the slots new or changed since the read before, until the next read", async () => {
    opensWithReads([
      { business: "Juniper Print Shop" },
      { business: "Juniper Print Shop", team: "two partners" },
    ]);

    render(<OnboardingPage />);
    await sendAnswer("I run Juniper Print Shop.");

    const panel = await screen.findByRole("region", { name: "Your profile" });
    await within(panel).findByText("Juniper Print Shop");
    expect(slotOf(panel, "Your work").dataset.changed).toBe("true");
    expect(slotOf(panel, "Who you work with").dataset.changed).toBe("false");

    await sendAnswer("Two partners and me.");

    await within(panel).findByText("two partners");
    await waitFor(() =>
      expect(slotOf(panel, "Your work").dataset.changed).toBe("false"),
    );
    expect(slotOf(panel, "Who you work with").dataset.changed).toBe("true");
    expect(slotOf(panel, "Your tools").dataset.changed).toBe("false");
  });

  it("keeps I'm done beside the text box while the interview runs", async () => {
    opensWithReads([{ business: "Juniper Print Shop" }]);

    render(<OnboardingPage />);
    await sendAnswer("I run Juniper Print Shop.");

    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    expect(
      await within(chat).findByRole("button", { name: "I'm done" }),
    ).toBeDefined();
    expect(screen.queryByRole("group", { name: /topics covered$/ })).toBeNull();
  });

  it("turns into Is this you? on I'm done with nothing sent, and sends the edited profile once on That's me", async () => {
    opensWithReads([CLOSING_DETAILS]);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("I run Juniper Print Shop with two partners.");
    await user.click(await screen.findByRole("button", { name: "I'm done" }));

    await screen.findByText("Is this you?");
    const panel = screen.getByRole("region", { name: "Your profile" });
    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    expect(chat.contains(panel)).toBe(false);
    expect(within(panel).getByText("Juniper Print Shop")).toBeDefined();
    expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
    expect(
      within(chat).getByRole("button", { name: "Keep going" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Start over" })).toBeNull();
    expect(finishCalls).toBe(0);

    await user.click(
      within(panel).getByRole("button", { name: "Edit who you work with" }),
    );
    const team = screen.getByRole("textbox", { name: "Who you work with" });
    await user.clear(team);
    await user.type(team, "just me{Enter}");
    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(finishBodies.map((body) => JSON.parse(body))).toEqual([
      {
        confirmed: true,
        corrections:
          "Not right: Who you work with: two partners\nAlso: Who you work with: just me",
        profile: {
          work: "Juniper Print Shop",
          customers: "",
          team: "just me",
          time: "",
          tools: "",
        },
      },
    ]);
  });

  it("turns into Is this you? in place at the end, with That's me in the panel only", async () => {
    closesBeside(CLOSING_DETAILS);

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");

    await screen.findByText("Is this you?");
    const panel = screen.getByRole("region", { name: "Your profile" });
    expect(
      within(panel).getByRole("button", { name: "Edit your work" }),
    ).toBeDefined();
    expect(
      within(panel).getByRole("button", { name: "Add your tools" }),
    ).toBeDefined();
    expect(within(panel).getAllByText("Not yet")).toHaveLength(3);
    expect(
      within(panel).getByRole("button", { name: "That's me" }),
    ).toBeDefined();
    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    expect(
      within(chat).queryByRole("button", { name: "That's me" }),
    ).toBeNull();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
    expect(
      within(chat).getByRole("button", { name: "Start over" }),
    ).toBeDefined();
  });

  it("sends a value added to an empty slot as an addition only", async () => {
    closesBeside(CLOSING_DETAILS);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Add your tools" }),
    );
    expect(screen.queryByText(/Enter to keep/)).toBeNull();
    await user.type(
      screen.getByRole("textbox", { name: "Your tools" }),
      "QuickBooks{Enter}",
    );
    expect(screen.queryByRole("button", { name: "Save" })).toBeNull();
    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(finishBodies.map((body) => JSON.parse(body))).toEqual([
      {
        confirmed: true,
        corrections: "Also: Your tools: QuickBooks",
        profile: {
          work: "Juniper Print Shop",
          customers: "",
          team: "two partners",
          time: "",
          tools: "QuickBooks",
        },
      },
    ]);
  });

  it("edits a row with Save and Cancel under a 16 px field, marking a saved change Updated", async () => {
    closesBeside(CLOSING_DETAILS);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Edit your work" }),
    );
    const work = screen.getByRole("textbox", { name: "Your work" });
    expect(work.className).toContain("text-body-lg");
    // Only the editor's gap sits between the field and its buttons.
    const field = work.closest('[data-slot="input-field"]') as HTMLElement;
    expect(field.className).not.toContain("mb-6");
    expect(field.className).toContain("mb-0");
    const save = screen.getByRole("button", { name: "Save" });
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDefined();
    expect(precedes(work, save)).toBe(true);
    await user.clear(work);
    await user.type(work, "Juniper Prints");

    await user.click(save);

    expect(screen.queryByRole("textbox", { name: "Your work" })).toBeNull();
    expect(screen.getByText("Juniper Prints")).toBeDefined();
    const panel = screen.getByRole("region", { name: "Your profile" });
    expect(within(panel).getAllByText("Updated")).toHaveLength(1);
    expect(within(panel).queryByText("Saved")).toBeNull();
    expect(
      within(panel).getByText("Updated").closest("dt")?.textContent,
    ).toContain("Your work");
    expect(document.activeElement).toBe(
      within(panel).getByRole("button", { name: "Edit your work" }),
    );
  });

  it("puts a row back on Cancel, with no Updated mark", async () => {
    closesBeside(CLOSING_DETAILS);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Edit your work" }),
    );
    const work = screen.getByRole("textbox", { name: "Your work" });
    await user.clear(work);
    await user.type(work, "Something else");

    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(screen.getByText("Juniper Print Shop")).toBeDefined();
    expect(screen.queryByText("Updated")).toBeNull();
  });

  it("puts a row back on Escape and sends nothing for it", async () => {
    closesBeside(CLOSING_DETAILS);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Edit your work" }),
    );
    const work = screen.getByRole("textbox", { name: "Your work" });
    await user.clear(work);
    await user.type(work, "Something else{Escape}");

    expect(screen.getByText("Juniper Print Shop")).toBeDefined();
    await user.click(screen.getByRole("button", { name: "That's me" }));
    await expectPlanStep();
    expect(finishBodies).toEqual(['{"confirmed":true}']);
  });

  it("shows a failed finish and the way on without the edits by the panel's button", async () => {
    closesBeside(CLOSING_DETAILS);
    finishAnswers = [{ status: 500, body: { detail: "down" } }];
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Add your tools" }),
    );
    await user.type(
      screen.getByRole("textbox", { name: "Your tools" }),
      "QuickBooks{Enter}",
    );
    await user.click(screen.getByRole("button", { name: "That's me" }));

    const panel = screen.getByRole("region", { name: "Your profile" });
    expect(await within(panel).findByRole("alert")).toBeDefined();
    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    expect(within(chat).queryByRole("alert")).toBeNull();
    await user.click(
      within(panel).getByRole("button", {
        name: "Continue without my changes",
      }),
    );

    await expectPlanStep();
    expect(finishBodies.at(-1)).toBe("");
  });

  it("keeps five empty slots and no button when nothing was heard, with Meet your team under the chat", async () => {
    closesBeside(null);

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");

    const meet = await screen.findByRole("button", { name: "Meet your team" });
    const panel = screen.getByRole("region", { name: "Your profile" });
    expect(within(panel).getAllByText("Not yet")).toHaveLength(5);
    expect(within(panel).queryByRole("button")).toBeNull();
    await userEvent.setup().click(meet);
    await expectPlanStep();
  });

  it("shows a handed-off interview with no corrections left read-only beside the chat", async () => {
    returnsClosed("handed_off");
    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({
        details: CLOSING_DETAILS,
      }),
    );

    render(<OnboardingPage />);

    const settled = await screen.findByRole("region", {
      name: "Here's what Otto has",
    });
    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    expect(chat.contains(settled)).toBe(false);
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
    expect(screen.queryByRole("button", { name: /^Edit / })).toBeNull();
  });
});

const CLOSING_DETAILS: InterviewDetails = {
  business: "Juniper Print Shop",
  team: "two partners",
};

const FIVE_SLOTS: InterviewDetails = {
  business: "Juniper Print Shop",
  role: "owner",
  customers: "local cafés",
  team: "two partners",
  time_sinks: ["quotes", "invoices"],
  tools: ["QuickBooks", "Gmail"],
};

// The details route, answering only once the test lets it.
function detailsOnceReleased(details: InterviewDetails | null) {
  let release = () => {};
  const released = new Promise<void>((resolve) => {
    release = resolve;
  });
  server.use(
    getGetOnboardingInterviewDetailsMockHandler200(async () => {
      await released;
      return { details };
    }),
  );
  return () => act(() => release());
}

// Whether a Meet your team button was ever on screen while it watched.
function watchForMeetYourTeam() {
  const seen = { meetYourTeam: false };
  const observer = new MutationObserver(() => {
    if (screen.queryByRole("button", { name: "Meet your team" })) {
      seen.meetYourTeam = true;
    }
  });
  observer.observe(document.body, { childList: true, subtree: true });
  return { seen, stop: () => observer.disconnect() };
}

// An interview Otto's goodbye closes on screen.
function closesOnScreen() {
  serverInterview = {
    messages: [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW, SUMMARY_ROW],
    stage: null,
    activeTurn: null,
  };
  startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
  server.use(
    ...interviewHandlers({ replyText: GOODBYE, stageAfterReply: "handed_off" }),
  );
}

describe("onboarding interview: the ending waits for what was heard", () => {
  it("shows no Meet your team while an interview opened already over is still being read", async () => {
    returnsClosed();
    const release = detailsOnceReleased(CLOSING_DETAILS);
    const watch = watchForMeetYourTeam();

    render(<OnboardingPage />);

    const chat = await screen.findByRole("region", {
      name: "Interview with Otto",
    });
    expect(
      await within(chat).findByRole("button", { name: "Start over" }),
    ).toBeDefined();
    const panel = screen.getByRole("region", { name: "Your profile" });
    expect(within(panel).getAllByRole("term")).toHaveLength(5);
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();

    await release();

    expect(await screen.findByText("Is this you?")).toBeDefined();
    watch.stop();
    expect(watch.seen.meetYourTeam).toBe(false);
  });

  it("shows no Meet your team while the read after Otto's goodbye is on its way", async () => {
    closesOnScreen();
    const release = detailsOnceReleased(CLOSING_DETAILS);
    const watch = watchForMeetYourTeam();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await screen.findByText(GOODBYE);
    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    await within(chat).findByRole("button", { name: "Start over" });

    await release();

    expect(await screen.findByText("Is this you?")).toBeDefined();
    watch.stop();
    expect(watch.seen.meetYourTeam).toBe(false);
  });

  it("offers Meet your team once the read answers with nothing heard", async () => {
    returnsClosed();
    const release = detailsOnceReleased(null);

    render(<OnboardingPage />);
    await screen.findByRole("button", { name: "Start over" });
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();

    await release();

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
  });

  it("keeps a narrow screen's card ending from offering Meet your team before the read answers", async () => {
    setScreenWidth(PHONE_WIDTH);
    returnsClosed();
    serverInterview = { ...serverInterview, ending: "02-profile-card" };
    const release = detailsOnceReleased(CLOSING_DETAILS);
    const watch = watchForMeetYourTeam();

    render(<OnboardingPage />);
    await screen.findByRole("button", { name: "Start over" });

    await release();

    expect(await screen.findByText("Is this you?")).toBeDefined();
    watch.stop();
    expect(watch.seen.meetYourTeam).toBe(false);
  });
});

describe("onboarding interview: the ending on a phone", () => {
  let scrollTo: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    setScreenWidth(PHONE_WIDTH);
    scrollTo = vi.spyOn(window, "scrollTo").mockImplementation(() => {});
  });

  afterEach(() => {
    scrollTo.mockRestore();
  });

  function closesWith(details: InterviewDetails | null) {
    closesOnScreen();
    server.use(getGetOnboardingInterviewDetailsMockHandler200({ details }));
  }

  it("ends on Is this you? above the chat with all five rows, Not yet and Add on an empty one, and no meter", async () => {
    closesWith({ ...CLOSING_DETAILS, topics: ["work", "team"] });

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");

    await screen.findByText("Is this you?");
    const card = screen.getByRole("region", { name: "Your profile" });
    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    expect(chat.contains(card)).toBe(false);
    expect(
      within(card)
        .getAllByRole("term")
        .map((term) => term.textContent),
    ).toEqual([
      "Your work",
      "Your customers",
      "Who you work with",
      "What eats your time",
      "Your tools",
    ]);
    expect(within(card).getAllByText("Not yet")).toHaveLength(3);
    const tools = slotOf(card, "Your tools");
    expect(within(tools).getByText("Not yet")).toBeDefined();
    expect(
      within(tools).getByRole("button", { name: "Add your tools" }),
    ).toBeDefined();
    expect(
      within(card).getByRole("button", { name: "Edit your work" }),
    ).toBeDefined();
    expect(
      within(screen.getByTestId("profile-card-footer")).getByRole("button", {
        name: "That's me",
      }),
    ).toBeDefined();
    expect(screen.queryByRole("group", { name: /topics covered$/ })).toBeNull();
    expect(
      screen.queryByRole("button", { name: "Done, build my team" }),
    ).toBeNull();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
    expect(screen.queryByRole("button", { name: "I'm done" })).toBeNull();
    expect(
      within(chat).getByRole("button", { name: "Start over" }),
    ).toBeDefined();
  });

  it.each([
    ["a phone", PHONE_WIDTH],
    ["a wide screen", DESKTOP_WIDTH],
  ])(
    "sends an added row and an edited row from %s as the same corrections and confirmed profile",
    async (_screen, width) => {
      setScreenWidth(width);
      closesWith(CLOSING_DETAILS);
      const user = userEvent.setup();

      render(<OnboardingPage />);
      await sendAnswer("Yes, that's right.");
      await user.click(
        await screen.findByRole("button", { name: "Add your tools" }),
      );
      await user.type(
        screen.getByRole("textbox", { name: "Your tools" }),
        "QuickBooks{Enter}",
      );
      await user.click(
        screen.getByRole("button", { name: "Edit who you work with" }),
      );
      const team = screen.getByRole("textbox", { name: "Who you work with" });
      await user.clear(team);
      await user.type(team, "just me{Enter}");
      await user.click(screen.getByRole("button", { name: "That's me" }));

      await expectPlanStep();
      expect(finishBodies.map((body) => JSON.parse(body))).toEqual([
        {
          confirmed: true,
          corrections:
            "Not right: Who you work with: two partners\nAlso: Who you work with: just me\nAlso: Your tools: QuickBooks",
          profile: {
            work: "Juniper Print Shop",
            customers: "",
            team: "just me",
            time: "",
            tools: "QuickBooks",
          },
        },
      ]);
    },
  );

  it("ends on Meet your team under the chat when nothing was heard", async () => {
    closesWith(null);

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");

    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    const meet = await within(chat).findByRole("button", {
      name: "Meet your team",
    });
    expect(
      within(chat).getByRole("button", { name: "Start over" }),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Your profile" })).toBeNull();
    await userEvent.setup().click(meet);
    await expectPlanStep();
    expect(finishBodies).toEqual([""]);
  });

  it("ends on Meet your team under the chat when what was heard cannot be read", async () => {
    closesOnScreen();
    server.use(
      http.get("/api/proxy/api/onboarding/brain-dump/interview/details", () =>
        HttpResponse.json({ detail: "unavailable" }, { status: 500 }),
      ),
    );

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");

    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    expect(
      await within(chat).findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByRole("region", { name: "Your profile" })).toBeNull();
    expect(screen.queryByText("Is this you?")).toBeNull();
  });

  it.each([
    ["smoothly", false, "smooth"],
    ["at once for a person who prefers less motion", true, "auto"],
  ])(
    "scrolls the window up to the card %s when the interview ends here",
    async (_how, isReduced, behavior) => {
      motionPreference.reduced = isReduced;
      closesWith(CLOSING_DETAILS);

      render(<OnboardingPage />);
      await sendAnswer("Yes, that's right.");
      await screen.findByText("Is this you?");

      expect(scrollTo).toHaveBeenCalledTimes(1);
      expect(scrollTo).toHaveBeenCalledWith({ top: 0, behavior });
    },
  );

  it("leaves the window where it is on a wide screen", async () => {
    setScreenWidth(DESKTOP_WIDTH);
    closesWith(CLOSING_DETAILS);

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await screen.findByText("Is this you?");

    expect(scrollTo).not.toHaveBeenCalled();
  });

  it("leaves the window where it is for an interview opened already over", async () => {
    returnsClosed();
    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({
        details: CLOSING_DETAILS,
      }),
    );

    render(<OnboardingPage />);
    await screen.findByText("Is this you?");

    expect(scrollTo).not.toHaveBeenCalled();
  });

  function answeredAndRunning() {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(
      ...interviewHandlers(),
      getGetOnboardingInterviewDetailsMockHandler200({
        details: CLOSING_DETAILS,
      }),
    );
  }

  it("opens Is this you? above the chat on I'm done, scrolled up to, with nothing sent until That's me", async () => {
    answeredAndRunning();
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await user.click(await screen.findByRole("button", { name: "I'm done" }));

    expect(await screen.findByText("Is this you?")).toBeDefined();
    const card = screen.getByRole("region", { name: "Your profile" });
    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    expect(chat.contains(card)).toBe(false);
    // The row drawing the card after the chat in the page reverses it, so
    // the card shows above the chat.
    const row = card.closest(".flex-col-reverse") as HTMLElement;
    expect(row.contains(chat)).toBe(true);
    expect(precedes(chat, card)).toBe(true);
    expect(within(card).getByText("Juniper Print Shop")).toBeDefined();
    expect(within(card).getByText("two partners")).toBeDefined();
    expect(
      within(card).getByRole("button", { name: "Edit your work" }),
    ).toBeDefined();
    expect(scrollTo).toHaveBeenCalledTimes(1);
    expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
    expect(
      within(chat).getByRole("button", { name: "Keep going" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Start over" })).toBeNull();
    expect(finishCalls).toBe(0);

    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(finishBodies).toEqual(['{"confirmed":true}']);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
  });

  it("shows a failed finish from the card after I'm done on the card, and sends it again on That's me", async () => {
    answeredAndRunning();
    finishAnswers = [{ status: 500 }];
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await user.click(await screen.findByRole("button", { name: "I'm done" }));
    await user.click(await screen.findByRole("button", { name: "That's me" }));

    const card = screen.getByRole("region", { name: "Your profile" });
    expect(
      await within(card).findByText("That didn't go through. Try again."),
    ).toBeDefined();
    const confirm = screen.getByRole("button", { name: "That's me" });
    expect(confirm).toHaveProperty("disabled", false);
    // A finish was sent, so the server may hold the interview closed: the
    // way back into it is gone and the start-over is offered.
    expect(screen.queryByRole("button", { name: "Keep going" })).toBeNull();
    expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();

    await user.click(confirm);

    await expectPlanStep();
    expect(finishBodies).toEqual(['{"confirmed":true}', '{"confirmed":true}']);
  });
});

describe("onboarding interview: the ending stays once the interview is over", () => {
  it("keeps Is this you? and its edit in place when the screen narrows after the close", async () => {
    closesOnScreen();
    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({
        details: CLOSING_DETAILS,
      }),
    );
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Add your tools" }),
    );
    await user.type(
      screen.getByRole("textbox", { name: "Your tools" }),
      "Quick",
    );

    setScreenWidth(PHONE_WIDTH);

    expect(screen.getByText("Is this you?")).toBeDefined();
    expect(
      (screen.getByRole("textbox", { name: "Your tools" }) as HTMLInputElement)
        .value,
    ).toBe("Quick");
    expect(screen.queryByRole("group", { name: /topics covered$/ })).toBeNull();
  });

  it("keeps Is this you? and its edit in place when the screen widens after the close", async () => {
    setScreenWidth(PHONE_WIDTH);
    closesOnScreen();
    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({
        details: { ...CLOSING_DETAILS, topics: ["work", "team"] },
      }),
    );
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Add your tools" }),
    );
    const tools = screen.getByRole("textbox", { name: "Your tools" });
    await user.type(tools, "Quick");

    setScreenWidth(DESKTOP_WIDTH);

    expect(screen.getByText("Is this you?")).toBeDefined();
    expect(screen.getByRole("textbox", { name: "Your tools" })).toBe(tools);
    expect((tools as HTMLInputElement).value).toBe("Quick");
    expect(
      screen.getAllByRole("region", { name: "Your profile" }),
    ).toHaveLength(1);
  });

  it.each([
    ["a wide screen", DESKTOP_WIDTH],
    ["a phone", PHONE_WIDTH],
  ])(
    "opens an interview already over on Is this you? on %s, whichever layout is stamped on it",
    async (_screen, width) => {
      setScreenWidth(width);
      returnsClosed();
      serverInterview.ending = "06-coverage-ring";
      server.use(
        getGetOnboardingInterviewDetailsMockHandler200({
          details: { ...CLOSING_DETAILS, topics: ["work"] },
        }),
      );

      render(<OnboardingPage />);

      expect(await screen.findByText("Is this you?")).toBeDefined();
      expect(
        screen.queryByRole("group", { name: /topics covered$/ }),
      ).toBeNull();
      expect(
        screen.queryByRole("button", { name: "Meet your team" }),
      ).toBeNull();
    },
  );
});

describe("onboarding interview: the panel's ending", () => {
  function closesWith(details: InterviewDetails) {
    closesOnScreen();
    server.use(getGetOnboardingInterviewDetailsMockHandler200({ details }));
  }

  it("lets the rows grow with the card, keeping the title above them and That's me stuck below", async () => {
    closesWith(FIVE_SLOTS);

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");

    const title = await screen.findByText("Is this you?");
    const rows = screen.getByTestId("profile-panel-rows");
    const confirm = screen.getByRole("button", { name: "That's me" });
    expect(rows.className).not.toContain("overflow-y-auto");
    expect(screen.getByTestId("profile-card-footer").contains(confirm)).toBe(
      true,
    );
    expect(screen.getByTestId("profile-card-footer").className).toContain(
      "sticky",
    );
    expect(within(rows).getAllByRole("term")).toHaveLength(5);
    expect(rows.contains(confirm)).toBe(false);
    expect(rows.contains(title)).toBe(false);
  });

  it("hands focus back to the row's button after Enter or Escape", async () => {
    closesWith(CLOSING_DETAILS);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Add your tools" }),
    );
    await user.type(
      screen.getByRole("textbox", { name: "Your tools" }),
      "QuickBooks{Enter}",
    );

    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Edit your tools" }),
    );

    await user.click(screen.getByRole("button", { name: "Edit your work" }));
    await user.type(
      screen.getByRole("textbox", { name: "Your work" }),
      " and more{Escape}",
    );

    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Edit your work" }),
    );
  });

  it("tabs from the field to Save and then Cancel with the row still being edited", async () => {
    closesWith(CLOSING_DETAILS);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Add your tools" }),
    );
    await user.type(
      screen.getByRole("textbox", { name: "Your tools" }),
      "QuickBooks",
    );

    await user.tab();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Save" }),
    );
    expect(screen.getByRole("textbox", { name: "Your tools" })).toBeDefined();

    await user.tab();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Cancel" }),
    );
    expect(screen.getByRole("textbox", { name: "Your tools" })).toBeDefined();
  });

  it("keeps the change on Save by keyboard, puts the row back on Cancel by keyboard, and hands focus back to the row's button", async () => {
    closesWith(CLOSING_DETAILS);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Add your tools" }),
    );
    await user.type(
      screen.getByRole("textbox", { name: "Your tools" }),
      "QuickBooks",
    );
    await user.tab();
    await user.keyboard("{Enter}");

    expect(screen.queryByRole("textbox", { name: "Your tools" })).toBeNull();
    expect(screen.getByText("QuickBooks")).toBeDefined();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Edit your tools" }),
    );

    await user.click(screen.getByRole("button", { name: "Edit your tools" }));
    await user.type(
      screen.getByRole("textbox", { name: "Your tools" }),
      ", Square",
    );
    await user.tab();
    await user.tab();
    await user.keyboard(" ");

    expect(screen.queryByRole("textbox", { name: "Your tools" })).toBeNull();
    expect(screen.getByText("QuickBooks")).toBeDefined();
    expect(screen.queryByText("QuickBooks, Square")).toBeNull();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Edit your tools" }),
    );
  });

  it("ends the edit, keeping what was typed, once focus leaves the field and its buttons", async () => {
    closesWith(CLOSING_DETAILS);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await user.click(
      await screen.findByRole("button", { name: "Add your tools" }),
    );
    await user.type(
      screen.getByRole("textbox", { name: "Your tools" }),
      "QuickBooks",
    );

    await user.click(screen.getByText("Is this you?"));

    expect(screen.queryByRole("textbox", { name: "Your tools" })).toBeNull();
    expect(screen.getByText("QuickBooks")).toBeDefined();
  });
});

describe("onboarding interview: a start sent again for the screen", () => {
  it("waits for the start on its way before sending the next, so the newest screen is heard last", async () => {
    const startBodies: unknown[] = [];
    const answered: number[] = [];
    let releaseSecond = () => {};
    const secondHeld = new Promise<void>((resolve) => {
      releaseSecond = resolve;
    });
    server.use(
      ...interviewHandlers(),
      http.post(
        "/api/proxy/api/onboarding/brain-dump/interview",
        async ({ request }) => {
          startBodies.push(JSON.parse(await request.text()));
          const count = startBodies.length;
          if (count === 2) await secondHeld;
          answered.push(count);
          return HttpResponse.json({
            session_id: SESSION_ID,
            turn_id: null,
            stage: null,
          });
        },
      ),
    );

    render(<OnboardingPage />);
    expect(await screen.findByText(GREETING)).toBeDefined();

    setScreenWidth(PHONE_WIDTH);
    await waitFor(() => expect(startBodies).toHaveLength(2));
    setScreenWidth(DESKTOP_WIDTH);
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
    expect(startBodies).toHaveLength(2);

    await act(async () => releaseSecond());

    await waitFor(() => expect(startBodies).toHaveLength(3));
    expect(startBodies).toEqual([
      { screen_ending: "02-profile-card" },
      { screen_ending: "06-coverage-ring" },
      { screen_ending: "02-profile-card" },
    ]);
    await waitFor(() => expect(answered).toEqual([1, 2, 3]));
  });
});

describe("onboarding interview: a start sent again that fails", () => {
  // The second start fails, asking for *retryAfterSeconds* before the next.
  function failsTheSecondStart(retryAfterSeconds: number) {
    const startBodies: unknown[] = [];
    const taken: unknown[] = [];
    server.use(
      ...interviewHandlers(),
      http.post(
        "/api/proxy/api/onboarding/brain-dump/interview",
        async ({ request }) => {
          const body = JSON.parse(await request.text());
          startBodies.push(body);
          if (startBodies.length === 2) {
            return HttpResponse.json(
              {
                detail: {
                  message: "busy",
                  retry_after_seconds: retryAfterSeconds,
                },
              },
              { status: 503 },
            );
          }
          taken.push(body);
          return HttpResponse.json({
            session_id: SESSION_ID,
            turn_id: null,
            stage: null,
          });
        },
      ),
    );
    return { startBodies, taken };
  }

  it("sends the screen's ending again by itself once the server's wait is over, so the server ends on the newest one", async () => {
    const { startBodies, taken } = failsTheSecondStart(1);

    render(<OnboardingPage />);
    expect(await screen.findByText(GREETING)).toBeDefined();

    setScreenWidth(PHONE_WIDTH);
    await waitFor(() => expect(startBodies).toHaveLength(2));

    await waitFor(() => expect(startBodies).toHaveLength(3), {
      timeout: 4_000,
    });
    expect(startBodies).toEqual([
      { screen_ending: "02-profile-card" },
      { screen_ending: "06-coverage-ring" },
      { screen_ending: "06-coverage-ring" },
    ]);
    expect(taken.at(-1)).toEqual({ screen_ending: "06-coverage-ring" });
  });

  it("sends nothing again before the server's wait is over, however often the step renders", async () => {
    const { startBodies } = failsTheSecondStart(300);

    render(<OnboardingPage />);
    expect(await screen.findByText(GREETING)).toBeDefined();

    setScreenWidth(PHONE_WIDTH);
    await waitFor(() => expect(startBodies).toHaveLength(2));
    await sendAnswer("I run Juniper Print Shop.");
    expect(await screen.findByText("I run Juniper Print Shop.")).toBeDefined();

    expect(startBodies).toHaveLength(2);
  });
});

describe("onboarding interview: an interview that is over whose session cannot be read", () => {
  it("offers Meet your team under the chat", async () => {
    returnsClosed();
    server.use(
      http.get("/api/proxy/api/chat/sessions/:sessionId", () =>
        HttpResponse.json({ detail: "unavailable" }, { status: 500 }),
      ),
    );

    render(<OnboardingPage />);

    const chat = await screen.findByRole("region", {
      name: "Interview with Otto",
    });
    expect(
      await within(chat).findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByText("Is this you?")).toBeNull();
  });
});

describe("onboarding interview: replies in the chat", () => {
  it("loads no image a reply names", async () => {
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(
      ...interviewHandlers({
        replyText:
          "Lovely. ![Shop sign](https://images.example.com/sign.png) What do you sell?",
      }),
    );

    render(<OnboardingPage />);
    await sendAnswer("I run Juniper Print Shop.");

    const chat = screen.getByRole("region", { name: "Interview with Otto" });
    expect(await within(chat).findByText(/What do you sell\?/)).toBeDefined();
    expect(chat.querySelector("img")).toBeNull();
  });
});

describe("onboarding interview: back to a profile already confirmed", () => {
  const CONFIRMED = {
    work: "Juniper Print Shop",
    customers: "",
    team: "three partners",
    time: "",
    tools: "",
  };

  // The person comes back to an interview handed off before, whose rows
  // they confirmed with a change.
  function returnsConfirmed(correctionsLeft: number) {
    returnsClosed("handed_off");
    serverInterview = { ...serverInterview, ending: "02-profile-card" };
    server.use(
      getGetOnboardingInterviewDetailsMockHandler200({
        details: CLOSING_DETAILS,
        confirmed_profile: CONFIRMED,
        corrections_left: correctionsLeft,
      }),
    );
  }

  function panel() {
    return screen.getByRole("region", { name: "Your profile" });
  }

  it("shows the confirmed rows as Is this you? beside the chat while corrections are left", async () => {
    returnsConfirmed(2);

    render(<OnboardingPage />);

    await screen.findByText("Is this you?");
    expect(within(panel()).getByText("three partners")).toBeDefined();
    expect(within(panel()).queryByText("two partners")).toBeNull();
    expect(
      within(panel()).getByRole("button", { name: "Edit who you work with" }),
    ).toBeDefined();
    expect(
      within(panel()).getByRole("button", { name: "Add your tools" }),
    ).toBeDefined();
    expect(screen.queryByText("Here's what Otto has")).toBeNull();
  });

  it("goes on with That's me and sends nothing when nothing changed", async () => {
    returnsConfirmed(2);

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(finishBodies).toEqual(['{"confirmed":true}']);
  });

  it("sends a second edit as the whole difference from what Otto heard, with the rows", async () => {
    returnsConfirmed(2);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await user.click(
      await screen.findByRole("button", { name: "Add your tools" }),
    );
    await user.type(
      screen.getByRole("textbox", { name: "Your tools" }),
      "QuickBooks{Enter}",
    );
    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(finishBodies.map((body) => JSON.parse(body))).toEqual([
      {
        confirmed: true,
        corrections:
          "Not right: Who you work with: two partners\nAlso: Who you work with: three partners\nAlso: Your tools: QuickBooks",
        profile: { ...CONFIRMED, tools: "QuickBooks" },
      },
    ]);
  });

  it("keeps the edits when a second correction fails, and offers the way on without them", async () => {
    returnsConfirmed(1);
    finishAnswers = [{ status: 500, body: { detail: "down" } }];
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await user.click(
      await screen.findByRole("button", { name: "Add your tools" }),
    );
    await user.type(
      screen.getByRole("textbox", { name: "Your tools" }),
      "QuickBooks{Enter}",
    );
    await user.click(screen.getByRole("button", { name: "That's me" }));

    expect(await within(panel()).findByRole("alert")).toBeDefined();
    expect(within(panel()).getByText("QuickBooks")).toBeDefined();
    await user.click(
      within(panel()).getByRole("button", {
        name: "Continue without my changes",
      }),
    );

    await expectPlanStep();
    expect(finishBodies.at(-1)).toBe("");
  });

  it("shows the confirmed rows read-only beside the chat once no corrections are left", async () => {
    returnsConfirmed(0);

    render(<OnboardingPage />);

    const settled = await screen.findByRole("region", {
      name: "Here's what Otto has",
    });
    expect(within(settled).getByText("three partners")).toBeDefined();
    expect(within(settled).queryByText("two partners")).toBeNull();
    expect(screen.queryByRole("button", { name: /^(Edit|Add) / })).toBeNull();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Continue" }));
    await expectPlanStep();
    expect(finishBodies).toEqual([""]);
  });

  it("shows the confirmed rows on the card on a phone, and sends a further edit from what Otto heard", async () => {
    setScreenWidth(PHONE_WIDTH);
    returnsConfirmed(2);
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await screen.findByText("Is this you?");
    expect(screen.getByText("three partners")).toBeDefined();
    await user.click(
      screen.getByRole("button", { name: "Edit who you work with" }),
    );
    const team = screen.getByRole("textbox", { name: "Who you work with" });
    await user.clear(team);
    await user.type(team, "three partners and a cousin");
    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(finishBodies.map((body) => JSON.parse(body))).toEqual([
      {
        confirmed: true,
        corrections:
          "Not right: Who you work with: two partners\nAlso: Who you work with: three partners and a cousin",
        profile: { ...CONFIRMED, team: "three partners and a cousin" },
      },
    ]);
  });

  it("shows the confirmed rows read-only on the card on a phone once no corrections are left", async () => {
    setScreenWidth(PHONE_WIDTH);
    returnsConfirmed(0);

    render(<OnboardingPage />);

    const settled = await screen.findByRole("region", {
      name: "Here's what Otto has",
    });
    expect(within(settled).getByText("three partners")).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Edit / })).toBeNull();
    expect(screen.queryByRole("button", { name: "That's me" })).toBeNull();
  });
});

// What the page sent of *event*, as PostHog receives it: an event sent with
// a once-per-tab key reaches it only the first time.
function sent(event: string) {
  const keys = new Set<string>();
  return vi
    .mocked(capturePostHogEvent)
    .mock.calls.filter(([name, , options]) => {
      if (name !== event) return false;
      const key = options?.oncePerTabKey;
      if (!key) return true;
      if (keys.has(key)) return false;
      keys.add(key);
      return true;
    })
    .map(([, properties]) => properties);
}

describe("onboarding interview: what the typed interview reports", () => {
  it("reports the typed interview started, once, when its start answers with it open", async () => {
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);
    await screen.findByText(GREETING);
    await sendAnswer("I run a bakery.");
    await screen.findByText(NEXT_QUESTION);

    expect(sent("interview_started")).toEqual([{ mode: "text" }]);
  });

  it("reports no start for an interview that answers already over", async () => {
    returnsClosed();

    render(<OnboardingPage />);
    await screen.findByRole("button", { name: "Meet your team" });

    expect(sent("interview_started")).toEqual([]);
    expect(sent("interview_ended")).toEqual([]);
    expect(sent("ending_shown")).toEqual([]);
  });

  it("reports the close and the ending once, with how many times the person answered", async () => {
    closesOnScreen();

    render(<OnboardingPage />);
    await sendAnswer("Yes, that's right.");
    await clickTheEndingsWayOn();
    await expectPlanStep();

    expect(sent("interview_ended")).toEqual([
      { mode: "text", reason: "closed", turns: 2 },
    ]);
    expect(sent("ending_shown")).toEqual([{ mode: "text", ending: "team" }]);
  });

  it("reports the person ended it from I'm done, and the ending it shows, once each", async () => {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(
      ...interviewHandlers(),
      getGetOnboardingInterviewDetailsMockHandler200({
        details: CLOSING_DETAILS,
      }),
    );
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await user.click(await screen.findByRole("button", { name: "I'm done" }));
    await screen.findByText("Is this you?");

    expect(sent("interview_ended")).toEqual([
      { mode: "text", reason: "user_done", turns: 1 },
    ]);
    expect(sent("ending_shown")).toEqual([{ mode: "text", ending: "team" }]);

    await user.click(screen.getByRole("button", { name: "That's me" }));
    await expectPlanStep();

    expect(sent("interview_ended")).toEqual([
      { mode: "text", reason: "user_done", turns: 1 },
    ]);
    expect(sent("ending_shown")).toEqual([{ mode: "text", ending: "team" }]);
    expect(sent("interview_finish_failed")).toEqual([]);
  });

  it("reports Keep going from the ending I'm done opened, and the end once", async () => {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await user.click(await screen.findByRole("button", { name: "I'm done" }));
    await user.click(await screen.findByRole("button", { name: "Keep going" }));
    await user.click(await screen.findByRole("button", { name: "I'm done" }));
    await screen.findByRole("button", { name: "Keep going" });

    expect(sent("ending_action")).toEqual([
      { mode: "text", ending: "team", action: "keep_going" },
    ]);
    expect(sent("interview_ended")).toEqual([
      { mode: "text", reason: "user_done", turns: 1 },
    ]);
  });

  it("reports a finish from the ending I'm done opened that gave up", async () => {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());
    finishAnswers = [{ status: 500 }];
    const user = userEvent.setup();

    render(<OnboardingPage />);
    await user.click(await screen.findByRole("button", { name: "I'm done" }));
    await clickTheEndingsWayOn();
    await screen.findByText("That didn't go through. Try again.");

    expect(sent("interview_finish_failed")).toEqual([
      { mode: "text", kind: "failed" },
    ]);
    expect(sent("interview_ended")).toEqual([
      { mode: "text", reason: "user_done", turns: 1 },
    ]);
    await waitFor(() =>
      expect(sent("ending_shown")).toEqual([{ mode: "text", ending: "team" }]),
    );
  });

  it("reports the kind of a finish turned away by the budget", async () => {
    returnsClosed();
    finishAnswers = [
      {
        status: 429,
        body: { detail: { message: "Tried a lot.", retry_after_seconds: 60 } },
      },
    ];

    render(<OnboardingPage />);
    await clickMeetYourTeam();
    await screen.findByText(/You've tried a few times already/);

    expect(sent("interview_finish_failed")).toEqual([
      { mode: "text", kind: "busy" },
    ]);
  });

  it.each([
    [409, { detail: "turn_in_progress" }, "failed"],
    [429, { detail: { message: "Busy.", retry_after_seconds: 60 } }, "busy"],
    [503, { detail: "Unavailable" }, "unavailable"],
  ])(
    "reports a typed start refused with %s as %s",
    async (status, body, kind) => {
      server.use(...interviewHandlers());
      startFailsWith(status, body);

      render(<OnboardingPage />);
      await screen.findByRole("button", { name: "Try again" });

      expect(sent("interview_start_failed")).toEqual([{ mode: "text", kind }]);
      expect(sent("interview_started")).toEqual([]);
    },
  );

  it("reports a skip from the typed interview, before and after the person answered", async () => {
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);
    await screen.findByText(GREETING);
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Skip for now" }));
    await expectPlanStep();

    expect(sent("interview_skipped")).toEqual([
      { mode: "text", from: "typed", answered: false },
    ]);
  });

  it("says the person had answered when they skip after answering", async () => {
    serverInterview.messages = [KICKOFF_ROW, GREETING_ROW, ANSWER_ROW];
    startsWith({ session_id: SESSION_ID, turn_id: null, stage: null });
    server.use(...interviewHandlers());

    render(<OnboardingPage />);
    await screen.findByText("I run a bakery with five staff.");
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Skip for now" }));
    await expectPlanStep();

    expect(sent("interview_skipped")).toEqual([
      { mode: "text", from: "typed", answered: true },
    ]);
  });

  it("sends no text a person typed with any of its events", async () => {
    closesOnScreen();

    render(<OnboardingPage />);
    await sendAnswer("A secret answer about my bakery.");
    await screen.findByRole("button", { name: ENDING_WAY_ON });

    const properties = JSON.stringify(
      vi
        .mocked(capturePostHogEvent)
        .mock.calls.map(([name, props]) => [name, props]),
    );
    expect(properties).toContain("interview_ended");
    expect(properties).not.toContain("secret answer");
    expect(properties).not.toContain(SESSION_ID);
  });
});

// The ending's way on: That's me on a card of what was heard, else Meet
// your team.
const ENDING_WAY_ON = /^(That's me|Meet your team)$/;

async function clickTheEndingsWayOn() {
  await userEvent
    .setup()
    .click(await screen.findByRole("button", { name: ENDING_WAY_ON }));
}
