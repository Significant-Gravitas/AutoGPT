import { resetCopilotChatRegistry } from "@/app/(platform)/copilot/copilotChatRegistry";
import { useCopilotStreamStore } from "@/app/(platform)/copilot/copilotStreamStore";
import {
  getEndOnboardingVoiceCallMockHandler202,
  getFinalizeBrainDumpMockHandler200,
  getFinishOnboardingVoiceCallMockHandler200,
  getGetOnboardingInterviewMockHandler200,
  getStartOnboardingInterviewMockHandler200,
  getStartOnboardingVoiceCallMockHandler200,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump.msw";
import {
  getGetV2GetPendingMessagesMockHandler200,
  getGetV2GetSessionMockHandler200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import type { FinalizeResponse } from "@/app/api/__generated__/models/finalizeResponse";
import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";
import { FrontendFlag } from "@/app/api/__generated__/models/frontendFlag";
import type { SessionDetailResponse } from "@/app/api/__generated__/models/sessionDetailResponse";
import type { VoiceCallStartResponse } from "@/app/api/__generated__/models/voiceCallStartResponse";
import type { VoiceCallStatusResponse } from "@/app/api/__generated__/models/voiceCallStatusResponse";
import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { capturePostHogEvent } from "@/services/analytics/posthog-capture";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import {
  act,
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import {
  DISCONNECT_REASON,
  type FakeRemoteTrack,
  FakeWebSocket,
  installVoiceFakes,
  RELAY_URL,
  type VoiceFakes,
} from "@/tests/integrations/voice-fakes";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse, type JsonBodyType, ws } from "msw";
import type { ReactNode } from "react";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import OnboardingPage from "../page";
import { reportCallStart } from "../steps/InterviewStep/components/VoiceCall/callTimings";
import { FINISH_WAIT_MS } from "../steps/InterviewStep/helpers";
import {
  ENDING_WINDOW_MS,
  HANGUP_FALLBACK_MS,
  OPENING_READ_TIMEOUT_MS,
  REATTACH_WINDOW_MS,
  ROOM_JOIN_TIMEOUT_MS,
  ROOM_PLAYOUT_MS,
} from "../steps/InterviewStep/components/VoiceCall/helpers";
import { useOnboardingWizardStore } from "../store";
import { makeProgress } from "./progress-fixture";

const BACKEND = "http://localhost:18006";
const USER_ID = "voice-user";
const SESSION_ID = "voice-session-1";
const CALL_ID = "a".repeat(32);
const OTHER_CALL_ID = "b".repeat(32);
const TOKEN = "start-token";
const TICKET = "resume-ticket";
const INTRO_PATH_KEY = "autogpt:onboarding-intro-path";
const TICKET_KEY = `autogpt:onboarding-voice-call:${USER_ID}`;
const GREETING = "Hi, I'm Otto, an AI. What do you do?";
const OPENING_QUESTION =
  "Hi, I'm Otto, an AI assistant here to help set up your team. What do you do, and what does your business or project look like?";
const ANDROID_PHONE =
  "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Mobile Safari/537.36";
// Any stage of the wait after a call.
const FINISHING_LINE =
  /^(Saving what you said|Reading it back|Building your plan)$/;
const VOICE = "/api/proxy/api/onboarding/brain-dump/interview/voice";
// What a call's `interview_ended` says of Otto's speech when no stats of it
// were read.
const NOT_LISTENED = {
  concealed_share: null,
  silent_concealed_share: null,
  packets_lost: null,
  jitter_ms_max: null,
  rtt_ms_max: null,
};
// WebRTC's stats for Otto's speech in a call's room: 5% of his speech made
// up for packets that never came and 25% of his silence filled, 18 ms of
// jitter, and a 142 ms round trip on the candidate pair in use.
const OTTO_STATS = [
  {
    id: "IT01A1",
    type: "inbound-rtp",
    kind: "audio",
    concealedSamples: 28_800,
    silentConcealedSamples: 24_000,
    totalSamplesReceived: 96_000,
    packetsLost: 12,
    jitter: 0.018,
  },
  { id: "T01", type: "transport", selectedCandidatePairId: "CP01" },
  { id: "CP01", type: "candidate-pair", currentRoundTripTime: 0.142 },
  { id: "CP02", type: "candidate-pair", currentRoundTripTime: 0.9 },
];
const OTTO_HEARD = {
  concealed_share: 0.05,
  silent_concealed_share: 0.25,
  packets_lost: 12,
  jitter_ms_max: 18,
  rtt_ms_max: 142,
};
const CAPS = {
  max_call_s: 300,
  soft_wrap_s: 30,
  max_agent_turns: 16,
  soft_wrap_turns: 2,
  idle_s: 20,
};

// The call's polls, shortened so a test waits on what the step does, not on
// the clock. Its limits keep their real lengths, so a slow runner never
// reaches one on the way to what a test expects; a test of a limit moves
// fake timers past it.
vi.mock(
  "../steps/InterviewStep/components/VoiceCall/helpers",
  async (importOriginal) => ({
    ...(await importOriginal<
      typeof import("../steps/InterviewStep/components/VoiceCall/helpers")
    >()),
    REATTACH_RETRY_MS: 20,
    ENDING_POLL_MS: 20,
    ENDING_SLOW_POLL_MS: 40,
    END_POLL_MS: 20,
    START_RETRY_MS: 20,
    OTTO_STATS_POLL_MS: 30,
  }),
);

vi.mock(
  "livekit-client",
  async () => (await import("@/tests/integrations/voice-fakes")).fakeLiveKit,
);

// The room's SDK fails to download while set.
let sdkFails = false;
vi.mock(
  "../steps/InterviewStep/components/VoiceCall/callRoom",
  async (importOriginal) => {
    const actual =
      await importOriginal<
        typeof import("../steps/InterviewStep/components/VoiceCall/callRoom")
      >();
    return {
      ...actual,
      loadLiveKit: () =>
        sdkFails
          ? Promise.reject(new Error("The chunk could not load"))
          : actual.loadLiveKit(),
    };
  },
);

vi.mock(
  "../steps/InterviewStep/components/VoiceCall/callTimings",
  async (importOriginal) => ({
    ...(await importOriginal<
      typeof import("../steps/InterviewStep/components/VoiceCall/callTimings")
    >()),
    reportCallStart: vi.fn(),
  }),
);

vi.mock("../steps/InterviewStep/helpers", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../steps/InterviewStep/helpers")>()),
  STAGE_READ_INTERVAL_MS: 50,
  STAGE_READ_WINDOW_MS: 400,
}));

vi.mock("@/services/analytics/posthog-capture", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/analytics/posthog-capture")
  >()),
  capturePostHogEvent: vi.fn(),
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
    user: { id: USER_ID, email: "voice@example.com", user_metadata: {} },
    refreshSession: vi.fn(() => Promise.resolve({ user: null })),
  }),
}));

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
  patchV1UpdateOnboardingState: () =>
    Promise.resolve({
      status: 200,
      data: { userId: USER_ID, wizardRevision: 1 },
    }),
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
vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: (flag: string) => flags[flag] ?? false,
  useFlagStatus: (flag: string) => ({
    enabled: flags[flag] ?? false,
    ready: true,
    answered: true,
  }),
}));

// --- The server's side -------------------------------------------------------

// A call's record as the call-state routes answer it.
type CallRecord = VoiceCallStatusResponse;

interface Answer {
  status: number;
  body?: JsonBodyType;
}

const ACCEPTED: FinalizeResponse = {
  status: "transcribed",
  input_mode: "typed",
};

// The finish's answer for a call whose take another take beat.
const SUPERSEDED_TAKE: FinalizeResponse = {
  status: "failed",
  input_mode: "typed",
  error_code: "superseded",
};

const DIDNT_HEAR_YOU =
  "We didn't hear you on that call. You can call again or type instead.";
const SAVE_FAILED =
  "Something went wrong saving that call. You can call again or type instead.";

function callRecord(overrides: Partial<CallRecord> = {}): CallRecord {
  return {
    call_id: CALL_ID,
    status: "handed_off",
    end_reason: "finished",
    hand_off: ACCEPTED,
    ...overrides,
  };
}

// The call screen's line on a call where Otto's voice reaches the microphone.
const HEARS_HIMSELF =
  "Otto can hear himself through your speakers, so he'll finish speaking before he listens. Headphones fix that.";

const ROOM_URL = "wss://agpt-test.livekit.cloud";
const ROOM_TOKEN = "room-token";
// A start: the relay's socket and the token for it, and the call's room and
// the browser's token for it.
const STARTED: VoiceCallStartResponse = {
  call_id: CALL_ID,
  relay_url: RELAY_URL,
  token: TOKEN,
  expires_in: 60,
  room: { url: ROOM_URL, token: ROOM_TOKEN },
  caps: CAPS,
};

// A live call as its reads answer: the relay's socket and the LiveKit
// project to rejoin it on.
function liveRoomRecord(overrides: Partial<CallRecord> = {}): CallRecord {
  return callRecord({
    status: "live",
    end_reason: null,
    hand_off: null,
    relay_url: RELAY_URL,
    livekit_url: ROOM_URL,
    ...overrides,
  });
}

// The person's typed interview as the step reads it: not opened yet, with a
// call on offer.
const NO_INTERVIEW = {
  session_id: null,
  stage: null,
  is_over: false,
  voice_available: true,
  livekit_url: ROOM_URL,
};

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

const KICKOFF_ROW = row(
  1,
  "user",
  "The user has opened the onboarding interview.",
  { hidden: true, kind: "onboarding_interview_kickoff" },
);
const GREETING_ROW = row(2, "assistant", GREETING);
const TYPED_ANSWER_ROW = row(3, "user", "I run a bakery with five staff.");
const TYPED_GOODBYE = "Thanks! Your team starts on the order emails first.";
const TYPED_GOODBYE_ROW = row(4, "assistant", TYPED_GOODBYE);

let latestCall: CallRecord | null;
// What the call's start answers.
let mintAnswer: VoiceCallStartResponse;
let callStates: Record<string, (CallRecord | "missing")[]>;
let typedMessages: SessionMessages;
let turnAnswer: Answer | null;
let mints: number;
// What each start asked for.
let mintBodies: unknown[];
let latestReads: number;
let statusReads: string[];
let finishes: string[];
let finishBodies: string[];
let ends: string[];
let typedStartCount: number;
let typedReads: number;
let skipBodies: unknown[];
let requests: string[];
let fakes: VoiceFakes;

function session(): SessionDetailResponse {
  return {
    id: SESSION_ID,
    created_at: "2026-11-09T00:00:00Z",
    updated_at: "2026-11-09T00:00:00Z",
    user_id: USER_ID,
    chat_status: "idle",
    messages: typedMessages,
    has_more_messages: false,
    oldest_sequence: null,
    active_stream: null,
    metadata: {
      dry_run: false,
      builder_graph_id: null,
      kind: "onboarding_interview",
      onboarding_interview_stage: null,
    },
    expert_id: null,
    background_pending: false,
  };
}

function handlers() {
  return [
    // The person's latest call, read when the step opens.
    http.get(VOICE, () => {
      latestReads += 1;
      if (latestCall) return HttpResponse.json(latestCall);
      return HttpResponse.json(
        { detail: "No such voice call" },
        { status: 404 },
      );
    }),
    getStartOnboardingVoiceCallMockHandler200(async ({ request }) => {
      mints += 1;
      mintBodies.push(await request.text());
      return mintAnswer;
    }),
    http.get(`${VOICE}/:callId`, ({ params }) => {
      const callId = String(params.callId);
      statusReads.push(callId);
      const queue = callStates[callId] ?? [];
      const next = queue.length > 1 ? queue.shift() : queue[0];
      if (!next || next === "missing") {
        return HttpResponse.json(
          { detail: "No such voice call" },
          { status: 404 },
        );
      }
      return HttpResponse.json(next);
    }),
    getFinishOnboardingVoiceCallMockHandler200(async ({ params, request }) => {
      finishes.push(String(params.callId));
      finishBodies.push(await request.text());
      return ACCEPTED;
    }),
    getEndOnboardingVoiceCallMockHandler202(
      ({ params }: { params: { callId?: unknown } }) => {
        const callId = String(params.callId);
        ends.push(callId);
        // The relay ends a call within a second of the request.
        callStates[callId] = [
          callRecord({ call_id: callId, end_reason: "superseded" }),
        ];
        return undefined;
      },
    ),
    http.get("/api/proxy/api/onboarding/brain-dump/interview", () => {
      typedReads += 1;
      return HttpResponse.json(NO_INTERVIEW);
    }),
    getStartOnboardingInterviewMockHandler200(() => {
      typedStartCount += 1;
      return { session_id: SESSION_ID, turn_id: null, stage: null };
    }),
    getGetV2GetSessionMockHandler200(() => session()),
    getGetV2GetPendingMessagesMockHandler200({ messages: [], count: 0 }),
    http.post(
      `${BACKEND}/api/chat/sessions/${SESSION_ID}/stream`,
      async ({ request }) => {
        if (turnAnswer) {
          return HttpResponse.json(turnAnswer.body ?? {}, {
            status: turnAnswer.status,
          });
        }
        return streamSseResponse(assistantTextChunks("Tell me more."), {
          abortSignal: request.signal,
        });
      },
    ),
    getFinalizeBrainDumpMockHandler200(async (info) => {
      skipBodies.push(await info.request.json());
      return { status: "completed", input_mode: "skipped" };
    }),
  ];
}

// The start's refusal once the account's voice budget is spent: no wait.
const VOICE_BUDGET_SPENT = {
  detail: {
    code: "voice_budget_spent",
    message:
      "You have used your voice time with Otto. Your progress is saved; you can type instead.",
    retry_after_seconds: null,
  },
};
const VOICE_TIME_USED =
  "You've used your voice time with Otto. Typing works right now.";

// The typed start, or the end of a call, answers only when the test calls the
// function this returns.
function held() {
  let release: () => void = () => undefined;
  const released = new Promise<void>((resolve) => {
    release = resolve;
  });
  return { release, released };
}

function holdTypedStart() {
  const { release, released } = held();
  server.use(
    http.post("/api/proxy/api/onboarding/brain-dump/interview", async () => {
      typedStartCount += 1;
      await released;
      return HttpResponse.json({ session_id: SESSION_ID, stage: null });
    }),
  );
  return release;
}

function holdCallEnd() {
  const { release, released } = held();
  server.use(
    http.post(`${VOICE}/:callId/end`, async () => {
      await released;
      return undefined;
    }),
  );
  return release;
}

// The call's start answers this once, ahead of the usual start.
function refuseCallStartOnce(answer: Answer) {
  server.use(
    http.post(
      VOICE,
      () => {
        mints += 1;
        return HttpResponse.json(answer.body ?? {}, { status: answer.status });
      },
      { once: true },
    ),
  );
}

function refuseTypedStartOnce(answer: Answer) {
  server.use(
    http.post(
      "/api/proxy/api/onboarding/brain-dump/interview",
      () => {
        typedStartCount += 1;
        return HttpResponse.json(answer.body ?? {}, { status: answer.status });
      },
      { once: true },
    ),
  );
}

function refuseTypedFinish(answer: Answer) {
  server.use(
    http.post("/api/proxy/api/onboarding/brain-dump/interview/finish", () =>
      HttpResponse.json(answer.body ?? {}, { status: answer.status }),
    ),
  );
}

// A ticket this tab kept, with this browser's token for the call's room, and
// anything else *extra* puts beside it.
function keepTicket(
  callId = CALL_ID,
  roomToken: string | null = ROOM_TOKEN,
  extra: Record<string, unknown> = {},
) {
  sessionStorage.setItem(
    TICKET_KEY,
    JSON.stringify({
      callId,
      ticket: TICKET,
      caps: CAPS,
      startedAt: Date.now() - 30_000,
      turnsLeft: 12,
      roomToken,
      ...extra,
    }),
  );
}

// --- The person's side -------------------------------------------------------

async function relaySocketAfter(previous?: FakeWebSocket) {
  return waitFor(() => {
    const socket = fakes.socket();
    if (!socket || socket === previous) throw new Error("No new socket yet");
    return socket;
  });
}

// The next joins of the call's room wait until the function this returns
// lets them in.
function holdRoomJoins() {
  return fakes.holdRoomJoins();
}

// The call's room, once the browser has asked to join it.
async function joiningRoom() {
  return waitFor(() => {
    const [room] = fakes.joinedRooms();
    if (!room) throw new Error("No room asked for yet");
    return room;
  });
}

async function talkToOtto() {
  await userEvent
    .setup()
    .click(await screen.findByRole("button", { name: "Talk to Otto" }));
}

// "Talk to Otto": the browser joins the call's room, and the relay's socket
// opens.
async function callOtto() {
  await talkToOtto();
  const socket = await relaySocketAfter();
  act(() => socket.accept());
  return socket;
}

function ready(socket: FakeWebSocket) {
  act(() =>
    socket.relay({
      type: "ready",
      call_id: CALL_ID,
      caps: CAPS,
      resume: TICKET,
    }),
  );
}

// A call gone live, in its room.
async function liveRoomCall() {
  const socket = await callOtto();
  const room = await joiningRoom();
  ready(socket);
  await screen.findByText("You're on the call with Otto");
  return { socket, room };
}

async function liveCall() {
  return (await liveRoomCall()).socket;
}

// Whether *first* comes before *second* in the page.
function precedes(first: Node, second: Node) {
  return Boolean(
    first.compareDocumentPosition(second) & Node.DOCUMENT_POSITION_FOLLOWING,
  );
}

function endCall(socket: FakeWebSocket, reason: string) {
  act(() => {
    socket.relay({ type: "ended", reason, elapsed_s: 92.4 });
    socket.close(1000);
  });
}

// The relay's answer to a start: the socket opens, and the relay refuses.
async function refusedStart(code: number, error?: Record<string, unknown>) {
  const socket = await callOtto();
  act(() => {
    if (error) socket.relay({ type: "error", ...error });
    socket.drop(code);
  });
  return socket;
}

// A finish of the call that answers only when the test lets it.
function holdFinish() {
  let answer: () => void = () => undefined;
  const answered = new Promise<void>((resolve) => {
    answer = resolve;
  });
  server.use(
    http.post(`${VOICE}/:callId/finish`, async ({ params }) => {
      finishes.push(String(params.callId));
      await answered;
      return HttpResponse.json(ACCEPTED);
    }),
  );
  return answer;
}

// Moves the clock on by *ms*, for a check that something does not happen:
// the test runs with fake timers that otherwise keep pace with real time.
async function passTime(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

function expectPlanStep() {
  return waitFor(() => expect(screen.getByTestId("step-plan")).toBeDefined());
}

// The person's words on an ending screen stay out of session replay.
function expectHiddenFromReplay(region: string) {
  expect(
    screen
      .getByRole("region", { name: region })
      .classList.contains("ph-no-capture"),
  ).toBe(true);
}

// The window's width, as the step reads it to place the call's progress.
const PHONE_WIDTH = 390;
const DESKTOP_WIDTH = 1280;
// jsdom's own width, put back after each test.
const DEFAULT_WIDTH = 1024;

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

function tracked(event: string) {
  return vi
    .mocked(capturePostHogEvent)
    .mock.calls.filter(([name]) => name === event)
    .map(([, properties]) => properties);
}

const backendSocket = ws.link("ws://localhost:8001/ws");

function onRequest({ request }: { request: Request }) {
  requests.push(new URL(request.url).pathname);
}

beforeEach(() => {
  flags = {
    [FrontendFlag.ONBOARDING_INTERVIEW]: true,
    [FrontendFlag.ONBOARDING_INTERVIEW_VOICE]: true,
  };
  latestCall = null;
  mintAnswer = STARTED;
  callStates = {};
  typedMessages = [KICKOFF_ROW, GREETING_ROW];
  turnAnswer = null;
  mints = 0;
  mintBodies = [];
  latestReads = 0;
  statusReads = [];
  finishes = [];
  finishBodies = [];
  ends = [];
  typedStartCount = 0;
  typedReads = 0;
  skipBodies = [];
  requests = [];
  vi.mocked(capturePostHogEvent).mockClear();
  fakes = installVoiceFakes();
  server.use(
    backendSocket.addEventListener("connection", () => {}),
    ...handlers(),
  );
  server.events.on("request:start", onRequest);
  useAuthStore.setState({
    user: { id: USER_ID, email: "voice@example.com", user_metadata: {} },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  useOnboardingWizardStore.getState().reset();
  resetCopilotChatRegistry();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.getState().setInitialPrompt(null);
  localStorage.clear();
  sessionStorage.clear();
  sdkFails = false;
  vi.mocked(reportCallStart).mockClear();
});

afterEach(() => {
  cleanup();
  setScreenWidth(DEFAULT_WIDTH);
  vi.useRealTimers();
  server.events.removeListener("request:start", onRequest);
  fakes.uninstall();
  useAuthStore.setState({ user: null, hasLoadedUser: false });
  // The plan step is a stand-in here: nothing reaches the subscription or
  // its checkout from the interview step.
  expect(
    requests.filter((path) => /subscription|checkout|credits/.test(path)),
  ).toEqual([]);
});

describe("onboarding interview by voice: opening", () => {
  it("keeps PR 1's typed step while the voice flag is off", async () => {
    flags = { [FrontendFlag.ONBOARDING_INTERVIEW]: true };

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(latestReads).toBe(0);
    expect(mints).toBe(0);
  });

  it("opens with Talk to Otto and Type instead, with nothing typed started", async () => {
    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Talk to Otto" }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();
    expect(
      screen.getByText(
        "Private to you · Saved as Otto memory · Downloadable anytime",
      ),
    ).toBeDefined();
    expect(latestReads).toBe(1);
    expect(typedStartCount).toBe(0);
  });

  it("types instead from the choice", async () => {
    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Type instead" }));

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(mints).toBe(0);
  });

  it("shows Otto's question the moment typing is chosen, and sends what was typed once the interview is open", async () => {
    const user = userEvent.setup();
    const openInterview = holdTypedStart();
    render(<OnboardingPage />);
    await user.click(
      await screen.findByRole("button", { name: "Type instead" }),
    );

    expect(await screen.findByText(OPENING_QUESTION)).toBeDefined();
    const box = screen.getByPlaceholderText("Type your answer…");
    await user.type(box, "I run a bakery.");
    const send = screen.getByRole<HTMLButtonElement>("button", {
      name: "Submit",
    });
    expect(send.disabled).toBe(true);

    openInterview();

    // The question as the server stored it takes the place of the one shown
    // meanwhile, and what was typed stays.
    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(screen.queryByText(OPENING_QUESTION)).toBeNull();
    expect(screen.getByPlaceholderText("Type your answer…")).toBe(box);
    expect((box as HTMLTextAreaElement).value).toBe("I run a bakery.");
    await waitFor(() => expect(send.disabled).toBe(false));
    await user.click(send);
    expect(await screen.findByText("Tell me more.")).toBeDefined();
  });

  it("waits for a typed interview opened before, whose words it does not know", async () => {
    server.use(
      http.get("/api/proxy/api/onboarding/brain-dump/interview", () =>
        HttpResponse.json({ ...NO_INTERVIEW, session_id: SESSION_ID }),
      ),
    );
    const openInterview = holdTypedStart();
    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Type instead" }));

    expect(await screen.findByText("Starting your interview…")).toBeDefined();
    expect(screen.queryByText(OPENING_QUESTION)).toBeNull();

    openInterview();
    expect(await screen.findByText(GREETING)).toBeDefined();
  });

  it("leads with typing on an Android phone, with the call second", async () => {
    const userAgent = vi
      .spyOn(navigator, "userAgent", "get")
      .mockReturnValue(ANDROID_PHONE);
    onTestFinished(() => userAgent.mockRestore());
    render(<OnboardingPage />);

    const type = await screen.findByRole("button", { name: "Type my answers" });
    const talk = screen.getByRole("button", { name: "Talk to Otto" });
    expect(type.className).toContain("bg-action");
    expect(talk.className).not.toContain("bg-action");
    expect(
      type.compareDocumentPosition(talk) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Type instead" })).toBeNull();
    expect(screen.getByText(/^Type your answers, or talk it/)).toBeDefined();

    await userEvent.setup().click(type);

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(mints).toBe(0);
  });

  it("opens the typed interview with the notice when the browser has denied the microphone", async () => {
    fakes.denyMicrophonePermission();

    render(<OnboardingPage />);

    expect(
      await screen.findByText(
        "Your browser blocked the microphone, so write here instead.",
      ),
    ).toBeDefined();
    expect(await screen.findByText(GREETING)).toBeDefined();
    // The latest call is still read first.
    expect(latestReads).toBe(1);
  });

  it("moves to the typed interview with the notice when the microphone is refused on the call", async () => {
    fakes.refuseMicrophone("NotAllowedError");

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Talk to Otto" }));

    expect(
      await screen.findByText(
        "Your browser blocked the microphone, so write here instead.",
      ),
    ).toBeDefined();
    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(mints).toBe(0);
    expect(tracked("voice_interview_mic_denied")).toEqual([{}]);
  });

  it("falls to the typed interview without a word when calls are off for the person", async () => {
    refuseCallStartOnce({
      status: 404,
      body: { detail: "Feature not available" },
    });

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Talk to Otto" }));

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(screen.queryByText(/couldn't start the call/)).toBeNull();
    expect(fakes.sockets).toEqual([]);
  });

  it("says when calls can be made again once the allowance is spent", async () => {
    refuseCallStartOnce({
      status: 429,
      body: {
        detail: {
          message: "You have made several calls.",
          retry_after_seconds: 1200,
        },
      },
    });

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Talk to Otto" }));

    const wait = await screen.findByText(
      "You can call Otto again in 20 minutes. Typing works right now.",
    );
    expect(wait.getAttribute("role")).toBe("status");
    expect(wait.className).toContain("text-foreground-secondary");
    expect(wait.className).not.toContain("text-error");
    expect(screen.queryByRole("alert")).toBeNull();
    const typeInstead = screen.getByRole("button", { name: "Type instead" });
    expect(typeInstead.className).toContain("bg-action");
    const call = screen.getByRole("button", { name: "Call in 20 min" });
    expect((call as HTMLButtonElement).disabled).toBe(true);
    expect(call.className).not.toContain("bg-action");
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
  });

  it("counts the call button down, and offers the call again once the wait is over", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    refuseCallStartOnce({
      status: 429,
      body: { detail: { message: "Calls used.", retry_after_seconds: 400 } },
    });
    render(<OnboardingPage />);
    await talkToOtto();
    expect(
      await screen.findByRole("button", { name: "Call in 7 min" }),
    ).toBeDefined();

    await passTime(120_000);
    expect(
      await screen.findByRole("button", { name: "Call in 5 min" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "You can call Otto again in 5 minutes. Typing works right now.",
      ),
    ).toBeDefined();

    await passTime(281_000);
    const talk = await screen.findByRole("button", { name: "Talk to Otto" });
    expect((talk as HTMLButtonElement).disabled).toBe(false);
    expect(talk.className).toContain("bg-action");
    expect(screen.queryByText(/Typing works right now/)).toBeNull();
  });

  it("says the voice time is used, leads with typing, and offers no call or countdown once the account's voice budget is spent", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    refuseCallStartOnce({ status: 429, body: VOICE_BUDGET_SPENT });

    render(<OnboardingPage />);
    await talkToOtto();

    const spent = await screen.findByText(VOICE_TIME_USED);
    expect(spent.getAttribute("role")).toBe("status");
    expect(spent.className).toContain("text-foreground-secondary");
    expect(spent.className).not.toContain("text-error");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(
      screen.getByRole("button", { name: "Type instead" }).className,
    ).toContain("bg-action");
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(screen.queryByRole("button", { name: /^Call in/ })).toBeNull();
    expect(screen.queryByText(/You can call Otto again/)).toBeNull();
    expect(screen.queryByText(/Talk it through with Otto/)).toBeNull();

    // No wait runs out: it stays that way.
    await passTime(2 * 3600 * 1000);
    expect(screen.getByText(VOICE_TIME_USED)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(mints).toBe(1);
  });

  it("leads with typing but keeps the call open when the wait is not said", async () => {
    refuseCallStartOnce({
      status: 429,
      body: { detail: { message: "Calls used." } },
    });
    render(<OnboardingPage />);
    await talkToOtto();

    expect(
      await screen.findByText(
        "You can call Otto again a little later. Typing works right now.",
      ),
    ).toBeDefined();
    const talk = screen.getByRole("button", { name: "Talk to Otto" });
    expect((talk as HTMLButtonElement).disabled).toBe(false);
    expect(
      screen.getByRole("button", { name: "Type instead" }).className,
    ).toContain("bg-action");
  });

  it("offers Rejoin and End that call when a call of the person's is live", async () => {
    keepTicket(OTHER_CALL_ID);
    refuseCallStartOnce({
      status: 409,
      body: { detail: { code: "call_in_progress", call_id: OTHER_CALL_ID } },
    });

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Talk to Otto" }));

    expect(await screen.findByRole("button", { name: "Rejoin" })).toBeDefined();
    expect(screen.getByRole("button", { name: "End that call" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
  });

  it("falls back to the choice when the latest call's read does not answer in time", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    server.use(
      http.get(VOICE, () => {
        latestReads += 1;
        return new Promise<never>(() => undefined);
      }),
    );

    render(<OnboardingPage />);
    await waitFor(() => expect(latestReads).toBe(1));
    await passTime(OPENING_READ_TIMEOUT_MS);

    expect(
      await screen.findByRole("button", { name: "Talk to Otto" }),
    ).toBeDefined();
  });

  it("starts no call on a browser that cannot join a call's room", async () => {
    fakes.unsupportBrowser();

    render(<OnboardingPage />);
    await talkToOtto();

    expect(
      await screen.findByText(
        "This browser can't make calls. You can type instead, or call from another browser.",
      ),
    ).toBeDefined();
    expect(mints).toBe(0);
    expect(tracked("voice_interview_start_failed")).toEqual([
      { stage: "browser", why: "unsupported" },
    ]);
    const microphone = await fakes.getUserMedia.mock.results[0].value;
    expect(microphone.getTracks()[0].stop).toHaveBeenCalled();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));
    expect(await screen.findByText(GREETING)).toBeDefined();
  });

  it("starts no call when the room's SDK does not load", async () => {
    sdkFails = true;

    render(<OnboardingPage />);
    await talkToOtto();

    expect(
      await screen.findByText(
        "We couldn't start the call. Try again, or type instead.",
      ),
    ).toBeDefined();
    expect(mints).toBe(0);
    expect(fakes.joinedRooms()).toEqual([]);
    expect(tracked("voice_interview_start_failed")).toEqual([
      { stage: "browser", why: "sdk" },
    ]);
  });

  it("says how long until Otto takes calls again when the start is refused for that long", async () => {
    refuseCallStartOnce({
      status: 503,
      body: {
        detail: {
          message: "Voice calls are not available right now.",
          retry_after_seconds: 5 * 3600,
        },
      },
    });

    render(<OnboardingPage />);
    await talkToOtto();

    expect(
      await screen.findByText(
        "Otto can't take calls right now. You can type instead, or try again in 5 hours.",
      ),
    ).toBeDefined();
    expect(fakes.joinedRooms()).toEqual([]);
  });

  it("lets go of the call's audio when the start is refused", async () => {
    refuseCallStartOnce({
      status: 429,
      body: { detail: { message: "Calls used.", retry_after_seconds: 600 } },
    });

    render(<OnboardingPage />);
    await talkToOtto();
    await screen.findByText(/Typing works right now/);

    // The context the click made, beside the aura's own.
    expect(fakes.contexts()[0].close).toHaveBeenCalled();
    const microphone = await fakes.getUserMedia.mock.results[0].value;
    expect(microphone.getTracks()[0].stop).toHaveBeenCalled();
    expect(fakes.joinedRooms()).toEqual([]);
  });

  it("starts no call when the server's start names no relay socket", async () => {
    mintAnswer = { ...STARTED, relay_url: "https://relay.example/call" };

    render(<OnboardingPage />);
    await talkToOtto();

    expect(
      await screen.findByText(
        "We couldn't start the call. Try again, or type instead.",
      ),
    ).toBeDefined();
    expect(fakes.sockets).toEqual([]);
    expect(fakes.joinedRooms()).toEqual([]);
    const microphone = await fakes.getUserMedia.mock.results[0].value;
    expect(microphone.getTracks()[0].stop).toHaveBeenCalled();
  });

  it("shows the live call the relay names when it refuses a start for it", async () => {
    render(<OnboardingPage />);

    await refusedStart(1008, {
      error: "call_in_progress",
      call_id: OTHER_CALL_ID,
    });

    expect(
      await screen.findByRole("button", { name: "End that call" }),
    ).toBeDefined();
  });

  it("tries the start again with the same token when the relay asks, then says calls are unavailable", async () => {
    render(<OnboardingPage />);
    let socket = await refusedStart(1013);
    for (let retry = 0; retry < 3; retry += 1) {
      socket = await relaySocketAfter(socket);
      act(() => socket.accept());
      act(() => socket.drop(1013));
    }

    expect(
      await screen.findByText(
        "Otto can't take calls right now. You can type instead, or try again in a moment.",
      ),
    ).toBeDefined();
    expect(fakes.sockets).toHaveLength(4);
    expect(fakes.sockets.map((each) => each.messages()[0])).toEqual(
      Array.from({ length: 4 }, () => ({ type: "start", token: TOKEN })),
    );
    expect(mints).toBe(1);
  });

  it("says the start failed when the relay refuses it outright", async () => {
    render(<OnboardingPage />);

    await refusedStart(1008, { error: "token_invalid" });

    expect(
      await screen.findByText(
        "We couldn't start the call. Try again, or type instead.",
      ),
    ).toBeDefined();
  });

  it("treats a refusal that names no call id as a start that failed", async () => {
    refuseCallStartOnce({
      status: 409,
      body: { detail: { code: "call_in_progress", call_id: "../../x/end" } },
    });

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Talk to Otto" }));

    expect(
      await screen.findByText(
        "We couldn't start the call. Try again, or type instead.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "End that call" })).toBeNull();
    expect(requests.filter((path) => path.includes(".."))).toEqual([]);
  });

  it("ends the live call and starts a new one from End that call", async () => {
    refuseCallStartOnce({
      status: 409,
      body: { detail: { code: "call_in_progress", call_id: OTHER_CALL_ID } },
    });
    callStates[OTHER_CALL_ID] = [
      callRecord({ call_id: OTHER_CALL_ID, status: "live", end_reason: null }),
    ];

    render(<OnboardingPage />);
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: "Talk to Otto" }),
    );
    const endThatCall = await screen.findByRole("button", {
      name: "End that call",
    });
    // No ticket in this tab: the call is on another device.
    expect(screen.queryByRole("button", { name: "Rejoin" })).toBeNull();
    expect(
      screen.getByText(
        "Your call with Otto is still going in another tab or on another device.",
      ),
    ).toBeDefined();
    await user.click(endThatCall);

    const socket = await relaySocketAfter();
    act(() => socket.accept());
    expect(ends).toEqual([OTHER_CALL_ID]);
    expect(mints).toBe(2);
    expect(socket.messages()[0]).toEqual({ type: "start", token: TOKEN });
  });
});

describe("onboarding interview by voice: the call", () => {
  it("starts the clock, and shows no count of turns, when the call goes live", async () => {
    render(<OnboardingPage />);
    const socket = await callOtto();
    expect(socket.url).toBe(RELAY_URL);
    expect(socket.messages()[0]).toEqual({ type: "start", token: TOKEN });

    ready(socket);

    expect(await screen.findByText("5:00 left")).toBeDefined();
    expect(screen.queryByText(/turns? left/)).toBeNull();
    // How long each step of the start took, from the microphone on, and
    // what the browser applied to the microphone.
    expect(tracked("interview_started")).toEqual([
      {
        mode: "voice",
        mint_s: expect.any(Number),
        room_s: expect.any(Number),
        ready_s: expect.any(Number),
        echo_cancellation: true,
        noise_suppression: true,
        auto_gain_control: false,
      },
    ]);
  });

  it("tells the person Otto can hear himself once the relay stops listening over him, for the rest of the call", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();
    expect(screen.queryByText(HEARS_HIMSELF)).toBeNull();

    act(() => socket.relay({ type: "duplex", mode: "half", by: "probe" }));

    const line = await screen.findByText(HEARS_HIMSELF);
    expect(line.getAttribute("role")).toBe("status");
    expect(tracked("voice_interview_echo")).toEqual([{ by: "probe" }]);
    act(() => socket.relay({ type: "turn_complete", turn: 0, turns_left: 15 }));
    expect(screen.getByText(HEARS_HIMSELF)).toBeDefined();

    endCall(socket, "finished");
    await waitFor(() =>
      expect(screen.queryByRole("button", { name: "Hang up" })).toBeNull(),
    );
    expect(screen.queryByText(HEARS_HIMSELF)).toBeNull();
  });

  it("says nothing of Otto hearing himself on a call the relay keeps listening on", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => {
      socket.relay({ type: "agent_text", text: "Hi, I'm Otto." });
      socket.relay({ type: "turn_complete", turn: 0, turns_left: 15 });
      socket.relay({ type: "user_text", text: "I run a bakery." });
    });

    expect(await screen.findByText("I run a bakery.")).toBeDefined();
    expect(screen.queryByText(HEARS_HIMSELF)).toBeNull();
    expect(tracked("voice_interview_echo")).toEqual([]);
  });

  it("reports how long the call took to reach Otto's first sound, once", async () => {
    render(<OnboardingPage />);
    const { room } = await liveRoomCall();
    act(() => {
      room.ottoJoins();
    });
    expect(reportCallStart).not.toHaveBeenCalled();

    act(() => fakes.ottoSounds());

    await waitFor(() => expect(reportCallStart).toHaveBeenCalledTimes(1));
    const [callId, marks] = vi.mocked(reportCallStart).mock.calls[0];
    expect(callId).toBe(CALL_ID);
    const steps = [
      marks.clicked,
      marks.granted,
      marks.minted,
      marks.joined,
      marks.ready,
      marks.firstSound,
    ];
    // Every step reached: the start and the microphone each from the click,
    // in either order, and then the rest, each no sooner than the one before.
    expect(steps.every((step) => typeof step === "number")).toBe(true);
    const [clicked, granted, minted, ...rest] = steps.map(Number);
    expect(clicked).toBeLessThanOrEqual(Math.min(granted, minted));
    const after = [Math.max(granted, minted), ...rest];
    expect([...after].sort((a, b) => a - b)).toEqual(after);
    // Otto's speech arriving again in the room is no second start.
    act(() => {
      room.ottoJoins();
    });
    await act(() => fakes.ottoSoundRead());
    expect(reportCallStart).toHaveBeenCalledTimes(1);
  });

  it("reports the start once Otto is heard before the call's ready reaches the page", async () => {
    render(<OnboardingPage />);
    const socket = await callOtto();
    act(() => {
      fakes.room()!.ottoJoins();
      fakes.ottoSounds();
    });
    // Otto's speech is heard while the page still waits for the ready.
    await act(() => fakes.ottoSoundRead());
    expect(reportCallStart).not.toHaveBeenCalled();

    ready(socket);

    await waitFor(() => expect(reportCallStart).toHaveBeenCalledTimes(1));
    const [callId, marks] = vi.mocked(reportCallStart).mock.calls[0];
    expect(callId).toBe(CALL_ID);
    expect(marks.firstSound).not.toBeNull();
    expect(Number(marks.firstSound)).toBeLessThanOrEqual(Number(marks.ready));
  });

  it("reports the start once the page is in the room, when the relay was ready and Otto heard first", async () => {
    const letIn = holdRoomJoins();
    render(<OnboardingPage />);
    const socket = await callOtto();
    const room = await joiningRoom();
    ready(socket);
    act(() => {
      room.ottoJoins();
      fakes.ottoSounds();
    });
    // Otto is heard while the page's join of the room has not settled.
    await act(() => fakes.ottoSoundRead());
    expect(reportCallStart).not.toHaveBeenCalled();

    act(() => letIn());

    await waitFor(() => expect(reportCallStart).toHaveBeenCalledTimes(1));
    const [callId, marks] = vi.mocked(reportCallStart).mock.calls[0];
    expect(callId).toBe(CALL_ID);
    expect(Number(marks.joined)).toBeGreaterThanOrEqual(Number(marks.ready));
    expect(Number(marks.joined)).toBeGreaterThanOrEqual(
      Number(marks.firstSound),
    );
  });

  it("reports how Otto's speech fared in the room when the call ends", async () => {
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();
    act(() => {
      room.ottoJoins();
      fakes.ottoStats(OTTO_STATS);
    });
    await waitFor(() => expect(fakes.ottoStatsReads()).toBeGreaterThan(0));

    endCall(socket, "finished");

    expect(tracked("interview_ended")).toEqual([
      {
        mode: "voice",
        reason: "finished",
        elapsed_s: 92.4,
        turns: 0,
        ...OTTO_HEARD,
      },
    ]);
  });

  it("warms the call's room before the person asks for a call", async () => {
    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Talk to Otto" }),
    ).toBeDefined();
    await waitFor(() => expect(fakes.preparedUrls()).toEqual([ROOM_URL]));
    // Nothing is minted or joined for someone who has not asked.
    expect(mints).toBe(0);
    expect(fakes.joinedRooms()).toEqual([]);
  });

  it("opens the call's socket while the browser still joins its room", async () => {
    const letIn = holdRoomJoins();
    render(<OnboardingPage />);
    await talkToOtto();

    const socket = await relaySocketAfter();
    act(() => socket.accept());
    expect(socket.messages()[0]).toEqual({ type: "start", token: TOKEN });
    const room = await joiningRoom();
    expect(room.published).toEqual([]);

    act(() => letIn());
    await waitFor(() => expect(room.published).toHaveLength(1));
    ready(socket);
    expect(
      await screen.findByText("You're on the call with Otto"),
    ).toBeDefined();
  });

  it("starts the call on the click while the browser asks for the microphone, and joins its room on Allow", async () => {
    const prompt = fakes.holdMicrophone();
    render(<OnboardingPage />);
    await talkToOtto();

    // The relay opens the call while the prompt is up; the room waits for
    // the microphone.
    const socket = await relaySocketAfter();
    act(() => socket.accept());
    expect(socket.messages()[0]).toEqual({ type: "start", token: TOKEN });
    expect(mints).toBe(1);
    expect(fakes.joinedRooms()).toEqual([]);
    expect(screen.getByText("Calling Otto…")).toBeDefined();

    act(() => prompt.allow());
    const room = await joiningRoom();
    await waitFor(() => expect(room.published).toHaveLength(1));
    ready(socket);

    expect(
      await screen.findByText("You're on the call with Otto"),
    ).toBeDefined();
    expect(mints).toBe(1);
    expect(fakes.sockets).toHaveLength(1);
  });

  it("reports no ended interview when the person types instead while the call is still ringing", async () => {
    fakes.holdMicrophone();
    render(<OnboardingPage />);
    await talkToOtto();
    const socket = await relaySocketAfter();
    act(() => socket.accept());
    expect(screen.getByText("Calling Otto…")).toBeDefined();

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(ends).toEqual([CALL_ID]);
    // Only the typed interview that opened started.
    await waitFor(() =>
      expect(tracked("interview_started")).toEqual([{ mode: "text" }]),
    );
    expect(tracked("interview_ended")).toEqual([]);
  });

  it("ends the call the click started when the microphone is refused, before anything is said to it", async () => {
    const prompt = fakes.holdMicrophone();
    render(<OnboardingPage />);
    await talkToOtto();
    const socket = await relaySocketAfter();
    act(() => socket.accept());

    act(() => prompt.refuse("NotAllowedError"));

    expect(
      await screen.findByText(
        "Your browser blocked the microphone, so write here instead.",
      ),
    ).toBeDefined();
    await waitFor(() => expect(ends).toEqual([CALL_ID]));
    // The call never went live: its socket closed with only the start sent,
    // and nothing joined its room.
    expect(socket.readyState).toBe(FakeWebSocket.CLOSED);
    expect(socket.messages()).toEqual([{ type: "start", token: TOKEN }]);
    expect(fakes.joinedRooms()).toEqual([]);
    // Only the typed interview that opened started.
    await waitFor(() =>
      expect(tracked("interview_started")).toEqual([{ mode: "text" }]),
    );
    expect(tracked("voice_interview_mic_denied")).toEqual([{}]);
  });

  it("ends the call a start answers with once the microphone was refused meanwhile, opening no socket for it", async () => {
    let answerStart = () => undefined as void;
    const answered = new Promise<void>((resolve) => {
      answerStart = resolve;
    });
    server.use(
      http.post(
        VOICE,
        async () => {
          mints += 1;
          await answered;
          return HttpResponse.json(STARTED);
        },
        { once: true },
      ),
    );
    const prompt = fakes.holdMicrophone();
    render(<OnboardingPage />);
    await talkToOtto();
    await waitFor(() => expect(mints).toBe(1));

    act(() => prompt.refuse("NotAllowedError"));
    expect(
      await screen.findByText(
        "Your browser blocked the microphone, so write here instead.",
      ),
    ).toBeDefined();
    act(() => answerStart());

    await waitFor(() => expect(ends).toEqual([CALL_ID]));
    expect(fakes.sockets).toEqual([]);
  });

  it("starts a fresh call on Allow when the prompt outlasted the relay's wait, with no error", async () => {
    const prompt = fakes.holdMicrophone();
    render(<OnboardingPage />);
    await talkToOtto();
    const first = await relaySocketAfter();
    act(() => first.accept());

    // The relay gave the call up while the prompt was still up.
    act(() => {
      first.relay({ type: "ended", reason: "client_gone", elapsed_s: 45 });
      first.close(1000);
    });
    expect(screen.getByText("Calling Otto…")).toBeDefined();
    mintAnswer = { ...STARTED, call_id: OTHER_CALL_ID, token: "fresh-token" };

    act(() => prompt.allow());

    const socket = await relaySocketAfter(first);
    act(() => socket.accept());
    expect(socket.messages()[0]).toEqual({
      type: "start",
      token: "fresh-token",
    });
    const room = await joiningRoom();
    await waitFor(() => expect(room.published).toHaveLength(1));
    ready(socket);
    expect(
      await screen.findByText("You're on the call with Otto"),
    ).toBeDefined();
    expect(mints).toBe(2);
    expect(screen.queryByText(/couldn't/)).toBeNull();
    expect(tracked("voice_interview_start_failed")).toEqual([]);
  });

  it("puts the call's ending above its words once the call has ended, and the words above the call's buttons before", async () => {
    callStates[CALL_ID] = [
      callRecord({ interview: "taken", ending: "02-profile-card" }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();
    act(() => {
      socket.relay({ type: "agent_text", text: "Hi, I'm Otto." });
      socket.relay({ type: "turn_complete", turn: 0, turns_left: 15 });
    });
    const caption = await screen.findByText("Hi, I'm Otto.");
    expect(
      precedes(caption, screen.getByRole("button", { name: "Hang up" })),
    ).toBe(true);

    endCall(socket, "finished");

    const meetTeam = await screen.findByRole("button", {
      name: "Meet your team",
    });
    expect(precedes(meetTeam, screen.getByText("Hi, I'm Otto."))).toBe(true);
  });

  it("captions what Otto and the person say", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => {
      socket.relay({ type: "agent_text", text: "Hi, I'm Otto." });
      socket.relay({ type: "agent_text", text: " What do you do?" });
      socket.relay({ type: "turn_complete", turn: 0, turns_left: 15 });
      socket.relay({ type: "user_text", text: "I run a bakery." });
    });

    expect(
      await screen.findByText("Hi, I'm Otto. What do you do?"),
    ).toBeDefined();
    expect(screen.getByText("I run a bakery.")).toBeDefined();
  });

  it("shows no count of Otto's turns as they complete, only the time left", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => socket.relay({ type: "turn_complete", turn: 0, turns_left: 15 }));

    expect(screen.queryByText(/turns? left/)).toBeNull();
    expect(screen.getByText(/^\d+:\d\d left$/)).toBeDefined();
  });

  it("re-attaches a dropped call with its ticket, showing Reconnecting then Reconnected", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => socket.drop(1006));
    expect(await screen.findByText("Reconnecting…")).toBeDefined();

    const again = await relaySocketAfter(socket);
    act(() => again.accept());
    expect(again.messages()[0]).toEqual({ type: "resume", ticket: TICKET });
    act(() => again.relay({ type: "resumed", gap_s: 1.2 }));

    expect(await screen.findByText("Reconnected")).toBeDefined();
    // The control socket came back; the call's room never went.
    expect(tracked("voice_interview_resumed")).toEqual([{ gap_s: 1.2 }]);
    expect(tracked("voice_interview_reconnected")).toEqual([]);
  });

  it("hangs up only from Hang up, and sends nothing on pagehide", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => {
      window.dispatchEvent(new Event("pagehide"));
    });
    expect(socket.messages().filter((m) => m.type === "hangup")).toEqual([]);

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Hang up" }));

    expect(socket.messages().filter((m) => m.type === "hangup")).toEqual([
      { type: "hangup" },
    ]);
  });

  it("rejoins a call still live after a reload, with the ticket kept in this tab", async () => {
    keepTicket();
    latestCall = liveRoomRecord();
    callStates[CALL_ID] = [latestCall];

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Rejoin" }));

    const socket = await relaySocketAfter();
    // The socket the server named for the call, read at the click.
    expect(socket.url).toBe(RELAY_URL);
    act(() => socket.accept());
    expect(socket.messages()[0]).toEqual({ type: "resume", ticket: TICKET });
    act(() => socket.relay({ type: "resumed", gap_s: 4.1 }));

    expect(await screen.findByText("Reconnected")).toBeDefined();
    expect(screen.getByText(/^\d+:\d\d left$/)).toBeDefined();
    expect(mints).toBe(0);
  });

  it("counts the turns heard before a rejoin when the call ends", async () => {
    keepTicket();
    latestCall = liveRoomRecord();
    callStates[CALL_ID] = [latestCall];

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Rejoin" }));
    const socket = await relaySocketAfter();
    act(() => socket.accept());
    act(() => socket.relay({ type: "resumed", gap_s: 4.1 }));
    callStates[CALL_ID] = [callRecord({ interview: "taken" })];
    endCall(socket, "finished");

    await screen.findByRole("button", { name: "Meet your team" });
    // The ticket kept 12 of 16 turns left: four were heard.
    expect(tracked("interview_ended")).toEqual([
      {
        mode: "voice",
        reason: "finished",
        elapsed_s: 92.4,
        turns: 4,
        ...NOT_LISTENED,
      },
    ]);
  });

  it("reports how Otto's speech fared in the room of a rejoined call", async () => {
    keepTicket();
    latestCall = liveRoomRecord();
    callStates[CALL_ID] = [latestCall];

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Rejoin" }));
    const socket = await relaySocketAfter();
    act(() => socket.accept());
    act(() => socket.relay({ type: "resumed", gap_s: 4.1 }));
    await waitFor(() => expect(fakes.room()?.url).toBe(ROOM_URL));
    act(() => {
      fakes.room()!.ottoJoins();
      fakes.ottoStats(OTTO_STATS);
    });
    await waitFor(() => expect(fakes.ottoStatsReads()).toBeGreaterThan(0));
    callStates[CALL_ID] = [callRecord({ interview: "taken" })];
    endCall(socket, "finished");

    await screen.findByRole("button", { name: "Meet your team" });
    expect(tracked("interview_ended")).toEqual([
      expect.objectContaining({ reason: "finished", ...OTTO_HEARD }),
    ]);
  });

  it("offers no Type instead while a dropped call re-attaches", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => socket.drop(1006));

    expect(await screen.findByText("Reconnecting…")).toBeDefined();
    expect(screen.queryByRole("button", { name: "Type instead" })).toBeNull();
  });

  it("keeps Skip away while the call is live and while its words are saved", async () => {
    callStates[CALL_ID] = [
      callRecord({ status: "transcribing", hand_off: null }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();

    endCall(socket, "finished");

    expect(
      await screen.findByText("That's everything Otto needed."),
    ).toBeDefined();
    expect(await screen.findByText("Reading it back")).toBeDefined();
    expect(screen.getByTestId("call-aura").dataset.working).toBe("true");
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
  });

  it("ends a live call through the REST API when the person types instead, then opens the typed interview", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(ends).toEqual([CALL_ID]);
    // The page told the relay nothing: the end route ends the call.
    expect(socket.messages().filter((m) => m.type === "hangup")).toEqual([]);
    expect(tracked("interview_ended")).toEqual([
      {
        mode: "voice",
        reason: "type_instead",
        elapsed_s: expect.any(Number),
        turns: 0,
        ...NOT_LISTENED,
      },
    ]);
  });

  it("shows Otto's question while the call the person left is still ending", async () => {
    const endTheCall = holdCallEnd();
    render(<OnboardingPage />);
    await liveCall();

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));

    expect(await screen.findByText(OPENING_QUESTION)).toBeDefined();
    expect(screen.queryByText("Ending the call…")).toBeNull();
    expect(
      screen.getByRole<HTMLButtonElement>("button", { name: "Submit" })
        .disabled,
    ).toBe(true);
    // The typed start would be refused while the call is live.
    expect(typedStartCount).toBe(0);

    endTheCall();

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(typedStartCount).toBe(1);
  });

  it("loses a dropped call once the relay's window passes, then reads its words", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    callStates[CALL_ID] = [callRecord({ end_reason: "client_gone" })];
    render(<OnboardingPage />);
    const socket = await liveCall();

    // The network is gone: the re-attach never opens.
    act(() => socket.drop(1006));
    expect(await screen.findByText("Reconnecting…")).toBeDefined();
    await passTime(REATTACH_WINDOW_MS);

    expect(await screen.findByText("The connection dropped.")).toBeDefined();
    expect(screen.getByText("What you said so far is saved.")).toBeDefined();
    expect(statusReads).toContain(CALL_ID);
  });

  it("shows the ending of a call that ended before the rejoin, and opens no socket", async () => {
    keepTicket();
    latestCall = callRecord({
      status: "live",
      end_reason: null,
      hand_off: null,
    });
    callStates[CALL_ID] = [callRecord({ interview: "taken" })];

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Rejoin" }));

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(fakes.sockets).toEqual([]);
  });

  it("lets the call go on in the tab that rejoined it, and takes nothing back", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    render(<OnboardingPage />);
    const socket = await liveCall();
    const microphone = await fakes.getUserMedia.mock.results[0].value;

    // The relay closes this socket because another tab rejoined the call.
    act(() => socket.drop(4000));

    expect(
      await screen.findByText(
        "Your call with Otto went on in another tab or on another device.",
      ),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "End that call" })).toBeDefined();
    // Past the whole re-attach window: no socket tries again.
    await passTime(REATTACH_WINDOW_MS + 1_000);
    expect(fakes.sockets).toEqual([socket]);
    expect(microphone.getTracks()[0].stop).toHaveBeenCalled();
  });

  it("stops the microphone as soon as the person hangs up", async () => {
    render(<OnboardingPage />);
    await liveCall();
    const microphone = await fakes.getUserMedia.mock.results[0].value;

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Hang up" }));

    expect(microphone.getTracks()[0].stop).toHaveBeenCalled();
  });

  it("puts no audio on the call's socket, and plays none it is sent", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => {
      socket.relayBinary();
      socket.relay({ type: "interrupted" });
      socket.relay({ type: "agent_text", text: "Still here." });
    });

    expect(await screen.findByText("Still here.")).toBeDefined();
    expect(socket.sent.every((data) => typeof data === "string")).toBe(true);
  });

  it("says Hang up again on the socket a re-attach brings", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Hang up" }));

    act(() => socket.drop(1006));
    const again = await relaySocketAfter(socket);
    act(() => again.accept());
    act(() => again.relay({ type: "resumed", gap_s: 0.8 }));

    expect(again.messages()).toEqual([
      { type: "resume", ticket: TICKET },
      { type: "hangup" },
    ]);
  });

  it("hangs up a call whose socket is re-attaching: the microphone stops, the re-attach says Hang up, and the end route ends it", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();

    act(() => socket.drop(1006));
    expect(await screen.findByText("Reconnecting…")).toBeDefined();
    await userEvent
      .setup({ advanceTimers: vi.advanceTimersByTime })
      .click(screen.getByRole("button", { name: "Hang up" }));

    await waitFor(() => expect(room.unpublished).toHaveLength(1));
    expect(
      screen.getByRole("button", { name: "Hang up" }).hasAttribute("disabled"),
    ).toBe(true);
    const again = await relaySocketAfter(socket);
    act(() => again.accept());
    act(() => again.relay({ type: "resumed", gap_s: 0.8 }));
    expect(again.messages()).toEqual([
      { type: "resume", ticket: TICKET },
      { type: "hangup" },
    ]);

    await passTime(HANGUP_FALLBACK_MS);
    await waitFor(() => expect(ends).toEqual([CALL_ID]));
  });

  it("ends the call through the REST API when the relay does not answer Hang up", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    render(<OnboardingPage />);
    await liveCall();

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Hang up" }));
    expect(ends).toEqual([]);
    await passTime(HANGUP_FALLBACK_MS);

    await waitFor(() => expect(ends).toEqual([CALL_ID]));
  });

  it("keeps the captions out of session replays", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => socket.relay({ type: "user_text", text: "I run a bakery." }));

    const captions = await screen.findByRole("log", { name: "Call captions" });
    expect(captions.classList.contains("ph-no-capture")).toBe(true);
  });

  it("keeps screen readers from reading the captions over the call, and lets them once it ends", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => socket.relay({ type: "user_text", text: "I run a bakery." }));
    const captions = await screen.findByRole("log", { name: "Call captions" });
    expect(captions.getAttribute("aria-live")).toBe("off");

    endCall(socket, "user_hangup");
    await screen.findByText("You ended the call.");

    expect(
      screen
        .getByRole("log", { name: "Call captions" })
        .getAttribute("aria-live"),
    ).toBe("polite");
  });

  it("carries on with the call past frames the relay never sends", async () => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => {
      socket.relay({ type: "agent_text" });
      socket.relay({ type: "turn_complete", turn: 0, turns_left: "many" });
      socket.relay({ type: "ready", call_id: CALL_ID });
      socket.relay({ type: "leg", leg: "websocket" });
      socket.relay({ type: "agent_text", text: "Still here." });
    });

    expect(await screen.findByText("Still here.")).toBeDefined();
    expect(screen.getByText(/^\d+:\d\d left$/)).toBeDefined();
    expect(screen.getByText("You're on the call with Otto")).toBeDefined();
  });
});

describe("onboarding interview by voice: how a call ends", () => {
  it("stops on Meet your team once a call with nothing to confirm is handed off, and goes on as path A when clicked", async () => {
    callStates[CALL_ID] = [
      callRecord({ status: "transcribing", hand_off: null }),
      callRecord({ status: "handed_off", interview: "taken" }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "finished");

    expect(await screen.findByText("Reading it back")).toBeDefined();
    expect(screen.getByText("That's everything Otto needed.")).toBeDefined();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();

    const meet = await screen.findByRole("button", { name: "Meet your team" });
    expect(screen.queryByTestId("step-plan")).toBeNull();
    expect(tracked("interview_ended")).toEqual([
      {
        mode: "voice",
        reason: "finished",
        elapsed_s: 92.4,
        turns: 0,
        ...NOT_LISTENED,
      },
    ]);

    await userEvent.setup().click(meet);

    await expectPlanStep();
    // Handed off as it closed: nothing more to send.
    expect(finishes).toEqual([]);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
    expect(tracked("team_screen_reached")).toEqual([
      { mode: "voice", path: "A" },
    ]);
  });

  it("stops on Meet your experts instead where organizations are on", async () => {
    flags[FrontendFlag.SHOW_ORG_SETTINGS] = true;
    callStates[CALL_ID] = [
      callRecord({ status: "transcribing", hand_off: null }),
      callRecord({ status: "handed_off", interview: "taken" }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "finished");

    expect(
      await screen.findByRole("button", { name: "Meet your experts" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
  });

  it("offers Try again through the finish route when the pipeline never ruled on the words", async () => {
    callStates[CALL_ID] = [
      callRecord({
        status: "failed",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "quality_check_unavailable",
        },
      }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "finished");
    const tryAgain = await screen.findByRole("button", { name: "Try again" });
    expect(
      screen.getByText(
        "What you said is kept, but we couldn't finish setting up from it yet.",
      ),
    ).toBeDefined();
    // The call ran to its close: the one way on is to hand it off again.
    expect(screen.queryByRole("button", { name: "Call again" })).toBeNull();
    await userEvent.setup().click(tryAgain);

    await expectPlanStep();
    expect(finishes).toEqual([CALL_ID]);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
  });

  it.each([
    ["idle", "We didn't hear anything for a while, so the call ended."],
    ["user_hangup", "You ended the call."],
  ])(
    "shows the lost screen with its three ways on after a call that ended with %s, and types from it",
    async (reason, ended) => {
      callStates[CALL_ID] = [callRecord({ end_reason: reason })];
      render(<OnboardingPage />);
      const socket = await liveCall();

      endCall(socket, reason);

      expect(await screen.findByText(ended)).toBeDefined();
      expect(screen.getByText("What you said so far is saved.")).toBeDefined();
      expect(
        screen.getByRole("button", { name: "Meet your team" }),
      ).toBeDefined();
      expect(screen.getByRole("button", { name: "Call again" })).toBeDefined();
      // The interview is still open behind a call hung up or cut off.
      expect(
        screen.getByRole("button", { name: "Skip for now" }),
      ).toBeDefined();

      await userEvent
        .setup()
        .click(screen.getByRole("button", { name: "Type instead" }));

      expect(await screen.findByText(GREETING)).toBeDefined();
      expect(typedStartCount).toBe(1);
    },
  );

  it("after a hang-up, says the person ended the call, then that their words are saved, with Meet your team leading Call again and Type instead", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "user_hangup");

    const ended = await screen.findByText("You ended the call.");
    const saved = screen.getByText("What you said so far is saved.");
    const meetTeam = screen.getByRole("button", { name: "Meet your team" });
    const callAgain = screen.getByRole("button", { name: "Call again" });
    const typeInstead = screen.getByRole("button", { name: "Type instead" });
    expect(precedes(ended, saved)).toBe(true);
    expect(precedes(saved, meetTeam)).toBe(true);
    expect(precedes(meetTeam, callAgain)).toBe(true);
    expect(precedes(callAgain, typeInstead)).toBe(true);
    // Meet your team is the one primary way on.
    expect(meetTeam.className).toContain("bg-action");
    expect(callAgain.className).not.toContain("bg-action");
    expect(typeInstead.className).not.toContain("bg-action");
  });

  it("announces how the call ended and what became of the words, without the ways on", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "user_hangup");

    const ended = await screen.findByText("You ended the call.");
    const announced = ended.closest('[role="status"]');
    expect(announced?.textContent).toContain("What you said so far is saved.");
    expect(announced?.textContent).not.toContain("Meet your team");
  });

  it("starts a new call from Call again after a hang-up", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "user_hangup");
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Call again" }));

    await relaySocketAfter(socket);
    expect(mints).toBe(2);
    expect(finishes).toEqual([]);
  });

  it("after a call that ended, Call again with the voice budget spent keeps the ending, says so and offers no call", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
    render(<OnboardingPage />);
    const socket = await liveCall();
    endCall(socket, "user_hangup");
    refuseCallStartOnce({ status: 429, body: VOICE_BUDGET_SPENT });

    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Call again" }));

    const spent = await screen.findByText(VOICE_TIME_USED);
    expect(spent.getAttribute("role")).toBe("status");
    expect(screen.getByText("What you said so far is saved.")).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Call again" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(mints).toBe(2);
    expect(tracked("voice_interview_start_failed")).toEqual([
      { stage: "server", why: "spent" },
    ]);

    // Meet your team still finishes the call's words.
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Meet your team" }));
    await expectPlanStep();
    expect(finishes).toEqual([CALL_ID]);
  });

  it("after a call that ended, Call again refused for any other reason shows the choice as before", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
    render(<OnboardingPage />);
    const socket = await liveCall();
    endCall(socket, "user_hangup");
    refuseCallStartOnce({ status: 503, body: { detail: "Unavailable" } });

    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Call again" }));

    expect(
      await screen.findByText(
        "Otto can't take calls right now. You can type instead, or try again in a moment.",
      ),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Talk to Otto" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
    expect(screen.queryByText(VOICE_TIME_USED)).toBeNull();
  });

  it.each([
    [
      "no_usable_speech",
      "We didn't hear you on that call. What you said before is still saved.",
    ],
    [
      "transcription_unavailable",
      "Something went wrong saving that call. What you said before is still saved.",
    ],
  ])(
    "offers Meet your team with the words of a call hung up before, after another call left %s",
    async (code, savedBefore) => {
      callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
      render(<OnboardingPage />);
      const user = userEvent.setup();
      const first = await liveCall();
      endCall(first, "user_hangup");
      const callAgain = await screen.findByRole("button", {
        name: "Call again",
      });
      // The second call leaves nothing to hand off, and the server's read of
      // the person's latest call looks back past it to the call before.
      mintAnswer = { ...STARTED, call_id: OTHER_CALL_ID };
      callStates[OTHER_CALL_ID] = [
        callRecord({
          call_id: OTHER_CALL_ID,
          status: "failed",
          end_reason: "user_hangup",
          hand_off: { status: "failed", input_mode: "typed", error_code: code },
        }),
      ];
      latestCall = callRecord({ end_reason: "user_hangup" });
      await user.click(callAgain);
      const second = await relaySocketAfter(first);
      act(() => second.accept());
      ready(second);
      await screen.findByText("You're on the call with Otto");

      endCall(second, "user_hangup");

      const saved = await screen.findByText(savedBefore);
      expect(precedes(screen.getByText("You ended the call."), saved)).toBe(
        true,
      );
      expect(screen.queryByText(DIDNT_HEAR_YOU)).toBeNull();
      const meetTeam = screen.getByRole("button", { name: "Meet your team" });
      const again = screen.getByRole("button", { name: "Call again" });
      const typeInstead = screen.getByRole("button", { name: "Type instead" });
      expect(precedes(meetTeam, again)).toBe(true);
      expect(precedes(again, typeInstead)).toBe(true);
      expect(meetTeam.className).toContain("bg-action");

      await user.click(meetTeam);

      await expectPlanStep();
      // The finish takes the earlier call, whose words are the take.
      expect(finishes).toEqual([CALL_ID]);
      expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
    },
  );

  it("opens the typed interview when a call leaves nothing and the person's typing superseded the call before it", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
    render(<OnboardingPage />);
    const user = userEvent.setup();
    const first = await liveCall();
    endCall(first, "user_hangup");
    const callAgain = await screen.findByRole("button", { name: "Call again" });
    mintAnswer = { ...STARTED, call_id: OTHER_CALL_ID };
    callStates[OTHER_CALL_ID] = [
      callRecord({
        call_id: OTHER_CALL_ID,
        status: "failed",
        end_reason: "user_hangup",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "no_usable_speech",
        },
      }),
    ];
    // The server's read looks back past the second call to the first, which
    // what the person typed since has superseded.
    latestCall = callRecord({
      end_reason: "user_hangup",
      interview: "superseded",
    });
    await user.click(callAgain);
    const second = await relaySocketAfter(first);
    act(() => second.accept());
    ready(second);
    await screen.findByText("You're on the call with Otto");

    endCall(second, "user_hangup");

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(typedStartCount).toBe(1);
    expect(screen.queryByText(DIDNT_HEAR_YOU)).toBeNull();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
    expect(finishes).toEqual([]);
  });

  it("offers another call or typing, never Try again, for a call whose words were not kept", async () => {
    callStates[CALL_ID] = [
      callRecord({
        status: "failed",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "some_new_failure",
        },
      }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "finished");

    expect(await screen.findByText(SAVE_FAILED)).toBeDefined();
    expect(screen.getByRole("button", { name: "Call again" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
    expect(screen.queryByText(/What you said is kept/)).toBeNull();
  });

  it.each([
    ["quality_check_unavailable", "Try again"],
    ["some_new_failure", "Call again"],
    ["no_usable_speech", "Call again"],
  ])(
    "never says Otto had everything it needed when a finished call's hand-off failed (%s)",
    async (code, wayOn) => {
      callStates[CALL_ID] = [
        callRecord({
          status: "failed",
          end_reason: "finished",
          hand_off: { status: "failed", input_mode: "typed", error_code: code },
        }),
      ];
      render(<OnboardingPage />);
      const socket = await liveCall();

      endCall(socket, "finished");

      expect(await screen.findByRole("button", { name: wayOn })).toBeDefined();
      expect(screen.getByText("Otto wrapped up the call.")).toBeDefined();
      expect(screen.queryByText("That's everything Otto needed.")).toBeNull();
    },
  );

  it("says it did not hear the person, with another call or typing, after a call where nothing was heard", async () => {
    callStates[CALL_ID] = [
      callRecord({
        status: "failed",
        end_reason: "user_hangup",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "no_usable_speech",
        },
      }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "user_hangup");

    expect(await screen.findByText(DIDNT_HEAR_YOU)).toBeDefined();
    expect(screen.getByRole("button", { name: "Call again" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
    expect(screen.queryByText(/We heard you/)).toBeNull();
  });

  it.each([["transcription_unavailable"], ["recording_unavailable"]])(
    "says something went wrong saving the call, never that the person was not heard, after %s",
    async (code) => {
      callStates[CALL_ID] = [
        callRecord({
          status: "failed",
          end_reason: "user_hangup",
          hand_off: { status: "failed", input_mode: "typed", error_code: code },
        }),
      ];
      render(<OnboardingPage />);
      const socket = await liveCall();

      endCall(socket, "user_hangup");

      expect(await screen.findByText(SAVE_FAILED)).toBeDefined();
      expect(screen.getByRole("button", { name: "Call again" })).toBeDefined();
      expect(
        screen.getByRole("button", { name: "Type instead" }),
      ).toBeDefined();
      expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
      expect(
        screen.queryByText(/didn't hear|heard you|nothing was heard/i),
      ).toBeNull();
    },
  );

  it("says it did not hear the person when a call's finish answers that nothing was heard", async () => {
    callStates[CALL_ID] = [
      callRecord({
        status: "failed",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "quality_check_unavailable",
        },
      }),
    ];
    server.use(
      getFinishOnboardingVoiceCallMockHandler200(({ params }) => {
        finishes.push(String(params.callId));
        return {
          status: "failed",
          input_mode: "typed",
          error_code: "no_usable_speech",
        };
      }),
    );
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "finished");
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Try again" }));

    expect(await screen.findByText(DIDNT_HEAR_YOU)).toBeDefined();
    expect(finishes).toEqual([CALL_ID]);
    expect(screen.queryByTestId("step-plan")).toBeNull();
  });

  it("keeps the call's ending and says the finish failed when the finish route errs", async () => {
    callStates[CALL_ID] = [
      callRecord({
        status: "failed",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "quality_check_unavailable",
        },
      }),
    ];
    server.use(
      http.post(`${VOICE}/:callId/finish`, ({ params }) => {
        finishes.push(String(params.callId));
        return HttpResponse.json({ detail: "Internal error" }, { status: 500 });
      }),
    );
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "finished");
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Try again" }));

    expect(
      await screen.findByText("That didn't go through. Try again."),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Try again" })).toHaveProperty(
      "disabled",
      false,
    );
    expect(finishes).toEqual([CALL_ID]);
  });

  it("keeps Skip and Back away while a call's finish is on its way", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "vendor_error" })];
    const answerFinish = holdFinish();
    render(<OnboardingPage />);
    const socket = await liveCall();
    endCall(socket, "vendor_error");

    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Meet your team" }));
    await waitFor(() => expect(finishes).toEqual([CALL_ID]));

    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Back" })).toBeNull();
    answerFinish();
    await expectPlanStep();
  });

  it("never moves on when the step goes away while a call's finish is on its way", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    callStates[CALL_ID] = [callRecord({ end_reason: "vendor_error" })];
    const answerFinish = holdFinish();
    render(<OnboardingPage />);
    const socket = await liveCall();
    endCall(socket, "vendor_error");
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Meet your team" }));
    await waitFor(() => expect(finishes).toEqual([CALL_ID]));
    const stepBefore = useOnboardingWizardStore.getState().currentStep;

    cleanup();
    answerFinish();
    await passTime(1_000);

    expect(useOnboardingWizardStore.getState().currentStep).toBe(stepBefore);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBeNull();
  });

  it("reports an ending once per call in a tab", async () => {
    callStates[CALL_ID] = [callRecord({ interview: "taken" })];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "finished");
    await screen.findByRole("button", { name: "Meet your team" });

    expect(
      vi
        .mocked(capturePostHogEvent)
        .mock.calls.filter(([name]) => name === "ending_shown"),
    ).toEqual([
      [
        "ending_shown",
        { mode: "voice", ending: "team" },
        { oncePerTabKey: `voice_ending_shown_${CALL_ID}_team` },
      ],
    ]);
  });

  it.each(["vendor_error", "user_hangup"])(
    "finishes a call that ended with %s before Meet your team moves on",
    async (reason) => {
      callStates[CALL_ID] = [callRecord({ end_reason: reason })];
      render(<OnboardingPage />);
      const socket = await liveCall();

      endCall(socket, reason);
      await userEvent
        .setup()
        .click(await screen.findByRole("button", { name: "Meet your team" }));

      await expectPlanStep();
      expect(finishes).toEqual([CALL_ID]);
      expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
    },
  );

  it("opens the typed interview when the call's finish answers that the person's typing superseded it", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "vendor_error" })];
    server.use(
      getFinishOnboardingVoiceCallMockHandler200(({ params }) => {
        finishes.push(String(params.callId));
        // The person typed into their interview after the call ended.
        callStates[CALL_ID] = [
          callRecord({ end_reason: "vendor_error", interview: "superseded" }),
        ];
        return SUPERSEDED_TAKE;
      }),
    );
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "vendor_error");
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Meet your team" }));

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(finishes).toEqual([CALL_ID]);
    expect(screen.queryByTestId("step-plan")).toBeNull();
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBeNull();
  });

  it("keeps the finishing state while a call's finish waits on a later call, then moves on", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "vendor_error" })];
    let laterCallSettled = false;
    server.use(
      http.post(`${VOICE}/:callId/finish`, ({ params }) => {
        finishes.push(String(params.callId));
        // A later call of the person's is still unsettled.
        if (!laterCallSettled) {
          return HttpResponse.json(
            { detail: { code: "call_not_ready" } },
            { status: 409 },
          );
        }
        return HttpResponse.json(ACCEPTED);
      }),
    );
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "vendor_error");
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Meet your team" }));

    expect(await screen.findByText(FINISHING_LINE)).toBeDefined();
    await waitFor(() => expect(finishes.length).toBeGreaterThanOrEqual(3));
    expect(screen.queryByText("That didn't go through. Try again.")).toBeNull();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();

    laterCallSettled = true;

    await expectPlanStep();
    expect(new Set(finishes)).toEqual(new Set([CALL_ID]));
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
  });

  it("offers Type instead past the wait while a call's finish waits, and stops finishing once the person types", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    callStates[CALL_ID] = [callRecord({ end_reason: "vendor_error" })];
    server.use(
      http.post(`${VOICE}/:callId/finish`, ({ params }) => {
        finishes.push(String(params.callId));
        return HttpResponse.json(
          { detail: { code: "call_not_ready" } },
          { status: 409 },
        );
      }),
    );
    render(<OnboardingPage />);
    const socket = await liveCall();
    const user = userEvent.setup();

    endCall(socket, "vendor_error");
    await user.click(
      await screen.findByRole("button", { name: "Meet your team" }),
    );
    expect(await screen.findByText(FINISHING_LINE)).toBeDefined();
    await passTime(ENDING_WINDOW_MS);
    await user.click(
      await screen.findByRole("button", { name: "Type instead" }),
    );

    expect(await screen.findByText(GREETING)).toBeDefined();
    // A finish already on its way lands first; after it, none is asked
    // again, well past the wait's slower reads (40 ms apart here).
    await passTime(100);
    const asked = finishes.length;
    await passTime(1_000);
    expect(finishes.length).toBe(asked);
    expect(screen.queryByTestId("step-plan")).toBeNull();
  });

  it("moves on as path A when the call's finish answers that another take beat it", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "vendor_error" })];
    server.use(
      getFinishOnboardingVoiceCallMockHandler200(({ params }) => {
        finishes.push(String(params.callId));
        return SUPERSEDED_TAKE;
      }),
    );
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "vendor_error");
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Meet your team" }));

    await expectPlanStep();
    expect(finishes).toEqual([CALL_ID]);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
  });

  it("reads a lost call's words before saying anything about typing, then shows the lost screen", async () => {
    const transcribing = callRecord({
      status: "transcribing",
      end_reason: "client_gone",
      hand_off: null,
    });
    callStates[CALL_ID] = [
      callRecord({ status: "live", end_reason: null, hand_off: null }),
      ...Array.from({ length: 6 }, () => transcribing),
      callRecord({ end_reason: "client_gone" }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => socket.drop(1006));
    const again = await relaySocketAfter(socket);
    // The relay holds no call for the ticket any more.
    act(() => again.drop(4404));

    expect(await screen.findByText("We lost the call.")).toBeDefined();
    expect(screen.queryByRole("button", { name: "Type instead" })).toBeNull();

    expect(await screen.findByText("The connection dropped.")).toBeDefined();
    expect(screen.getByText("What you said so far is saved.")).toBeDefined();
    expect(statusReads.length).toBeGreaterThanOrEqual(8);
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();
  });

  it("reports how a lost call ended when the person types before its words have an answer", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    callStates[CALL_ID] = [
      callRecord({ status: "live", end_reason: null, hand_off: null }),
      callRecord({
        status: "transcribing",
        end_reason: "client_gone",
        hand_off: null,
      }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => socket.drop(1006));
    const again = await relaySocketAfter(socket);
    act(() => again.drop(4404));
    expect(await screen.findByText("We lost the call.")).toBeDefined();
    await passTime(ENDING_WINDOW_MS);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Type instead" }));

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(tracked("interview_ended")).toEqual([
      {
        mode: "voice",
        reason: "client_gone",
        elapsed_s: expect.any(Number),
        turns: 0,
        ...NOT_LISTENED,
      },
    ]);
  });

  it("offers typing, another call or skipping when the call's words said too little", async () => {
    callStates[CALL_ID] = [
      callRecord({
        status: "failed",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "insufficient_content",
        },
      }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "finished");

    expect(
      await screen.findByText(/We heard you, but there wasn't enough/),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Continue without it" }),
    ).toBeDefined();
    // Read out without its ways on, which keep the other endings' size.
    const said = screen.getByRole("alert");
    expect(said.textContent).toMatch(/We heard you, but there wasn't enough/);
    expect(said.querySelector("button")).toBeNull();
    // A call keeps its own not-enough screen; the brain dump's asks its
    // question instead.
    expect(
      screen.queryByRole("heading", {
        name: "What do you want off your plate?",
      }),
    ).toBeNull();

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Call again" }));

    await relaySocketAfter(socket);
    expect(mints).toBe(2);
  });

  it.each(["transcribing", "handing_off"] as const)(
    "keeps the finishing stage beside Type instead past the wait while the call is %s, and stops reading the call once the person types",
    async (status) => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      callStates[CALL_ID] = [callRecord({ status, hand_off: null })];
      render(<OnboardingPage />);
      const socket = await liveCall();

      endCall(socket, "finished");
      await passTime(ENDING_WINDOW_MS);
      const typeInstead = await screen.findByRole("button", {
        name: "Type instead",
      });
      expect(
        screen.getByText(
          status === "transcribing" ? "Reading it back" : "Building your plan",
        ),
      ).toBeDefined();

      await userEvent.setup().click(typeInstead);
      expect(await screen.findByText(GREETING)).toBeDefined();
      const readsWhenTyping = statusReads.length;
      // Well past the wait's slower reads (40 ms apart here).
      await passTime(1_000);

      expect(statusReads.length).toBe(readsWhenTyping);
    },
  );
});

describe("onboarding interview by voice: one interview, typed or spoken", () => {
  it("shows the ending of the call the typed start names as the interview's take", async () => {
    flags = { [FrontendFlag.ONBOARDING_INTERVIEW]: true };
    refuseTypedStartOnce({
      status: 409,
      body: {
        detail: { code: "onboarding_interview_closed", call_id: CALL_ID },
      },
    });
    callStates[CALL_ID] = [callRecord({ interview: "taken" })];

    render(<OnboardingPage />);
    const meet = await screen.findByRole("button", { name: "Meet your team" });
    expect(screen.getByText("That's everything Otto needed.")).toBeDefined();
    await userEvent.setup().click(meet);

    await expectPlanStep();
    expect(finishes).toEqual([]);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
  });

  it("moves on as path A with no finish when the call the typed start names has expired", async () => {
    flags = { [FrontendFlag.ONBOARDING_INTERVIEW]: true };
    refuseTypedStartOnce({
      status: 409,
      body: {
        detail: { code: "onboarding_interview_closed", call_id: CALL_ID },
      },
    });
    callStates[CALL_ID] = ["missing"];

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Meet your team" }));

    await expectPlanStep();
    expect(finishes).toEqual([]);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
  });

  it("ends the live call from End that call and opens the typed interview again", async () => {
    flags = { [FrontendFlag.ONBOARDING_INTERVIEW]: true };
    refuseTypedStartOnce({
      status: 409,
      body: { detail: { code: "call_in_progress", call_id: OTHER_CALL_ID } },
    });
    callStates[OTHER_CALL_ID] = [
      callRecord({ call_id: OTHER_CALL_ID, status: "live", end_reason: null }),
    ];

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "End that call" }));

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(ends).toEqual([OTHER_CALL_ID]);
    expect(typedStartCount).toBe(2);
  });

  it("takes a turn refused for a live call off the chat and back into the composer", async () => {
    turnAnswer = {
      status: 409,
      body: { detail: { code: "call_in_progress", call_id: OTHER_CALL_ID } },
    };
    callStates[OTHER_CALL_ID] = [
      callRecord({ call_id: OTHER_CALL_ID, status: "live", end_reason: null }),
    ];
    render(<OnboardingPage />);
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: "Type instead" }),
    );
    const input = await screen.findByPlaceholderText("Type your answer…");
    await waitFor(() => expect(input).toHaveProperty("disabled", false));

    await user.type(input, "One more thing.");
    await user.keyboard("{Enter}");

    const endThatCall = await screen.findByRole("button", {
      name: "End that call",
    });

    turnAnswer = null;
    await user.click(endThatCall);

    const again = await screen.findByPlaceholderText("Type your answer…");
    await waitFor(() =>
      expect(again).toHaveProperty("value", "One more thing."),
    );
    // The refused message is not on the chat, and counts as no answer.
    expect(
      screen.queryByText("One more thing.", {
        ignore: "textarea, script, style",
      }),
    ).toBeNull();
    expect(screen.queryByRole("button", { name: "I'm done" })).toBeNull();
  });

  it("shows the call's ending, not an error on the chat, when a typed turn is refused for a call that took the interview", async () => {
    turnAnswer = {
      status: 409,
      body: {
        detail: { code: "onboarding_interview_closed", call_id: CALL_ID },
      },
    };
    callStates[CALL_ID] = [callRecord({ interview: "taken" })];
    render(<OnboardingPage />);
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: "Type instead" }),
    );
    const input = await screen.findByPlaceholderText("Type your answer…");
    await waitFor(() => expect(input).toHaveProperty("disabled", false));

    await user.type(input, "One more thing.");
    await user.keyboard("{Enter}");

    expect(
      await screen.findByText("That's everything Otto needed."),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();
    expect(screen.queryByText(/onboarding_interview_closed/)).toBeNull();
  });

  it("shows the call's ending when the typed finish is refused for a call that took the interview", async () => {
    typedMessages = [KICKOFF_ROW, GREETING_ROW, TYPED_ANSWER_ROW];
    callStates[CALL_ID] = [callRecord({ interview: "taken" })];
    refuseTypedFinish({
      status: 409,
      body: {
        detail: { code: "onboarding_interview_closed", call_id: CALL_ID },
      },
    });
    render(<OnboardingPage />);
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: "Type instead" }),
    );
    await user.click(await screen.findByRole("button", { name: "I'm done" }));
    await user.click(
      await screen.findByRole("button", {
        name: /^(That's me|Meet your team)$/,
      }),
    );

    expect(
      await screen.findByText("That's everything Otto needed."),
    ).toBeDefined();
    await user.click(screen.getByRole("button", { name: "Meet your team" }));

    await expectPlanStep();
    expect(finishes).toEqual([]);
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("A");
  });

  it("offers End that call when the typed finish is refused for a live call", async () => {
    typedMessages = [KICKOFF_ROW, GREETING_ROW, TYPED_ANSWER_ROW];
    callStates[OTHER_CALL_ID] = [
      callRecord({ call_id: OTHER_CALL_ID, status: "live", end_reason: null }),
    ];
    refuseTypedFinish({
      status: 409,
      body: { detail: { code: "call_in_progress", call_id: OTHER_CALL_ID } },
    });
    render(<OnboardingPage />);
    const user = userEvent.setup();
    await user.click(
      await screen.findByRole("button", { name: "Type instead" }),
    );
    await user.click(await screen.findByRole("button", { name: "I'm done" }));
    await user.click(
      await screen.findByRole("button", {
        name: /^(That's me|Meet your team)$/,
      }),
    );

    expect(
      await screen.findByText(
        "Your call with Otto is still going in another tab or on another device.",
      ),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "End that call" })).toBeDefined();
    expect(screen.queryByText("That didn't go through. Try again.")).toBeNull();
    expect(screen.queryByTestId("step-plan")).toBeNull();
  });

  it("opens the typed interview with no call screen when a later take superseded the latest call", async () => {
    latestCall = callRecord({ interview: "superseded" });

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Meet your team" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(statusReads).toEqual([]);
  });

  it("opens the call's ending when the latest call took the interview, even with typed turns in the session", async () => {
    typedMessages = [KICKOFF_ROW, GREETING_ROW, TYPED_ANSWER_ROW];
    latestCall = callRecord({ end_reason: "client_gone", interview: "taken" });

    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Call again" })).toBeNull();
    expect(screen.queryByText(GREETING)).toBeNull();
    // The typed interview is never read first.
    expect(typedStartCount).toBe(0);
  });

  it("shows a hung-up call's ending again when the person comes back, with its three ways on", async () => {
    latestCall = callRecord({ end_reason: "user_hangup" });

    render(<OnboardingPage />);

    expect(await screen.findByText("You ended the call.")).toBeDefined();
    expect(screen.getByText("What you said so far is saved.")).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Call again" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();
    // Nothing is decided until the person picks a way on.
    expect(finishes).toEqual([]);
    expect(typedStartCount).toBe(0);
  });

  it("shows the earlier call a reload answers, not the call this tab made last", async () => {
    // This tab's last call settled without words, so the server's read
    // looks through it to the call before.
    keepTicket(OTHER_CALL_ID);
    latestCall = callRecord({ end_reason: "client_gone" });

    render(<OnboardingPage />);

    expect(await screen.findByText("The connection dropped.")).toBeDefined();
    expect(screen.getByText("What you said so far is saved.")).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Rejoin" })).toBeNull();
    expect(statusReads).not.toContain(OTHER_CALL_ID);
    expect(fakes.sockets).toHaveLength(0);
  });

  it("opens a finished typed interview as its transcript in a new tab, with no choice and no Skip", async () => {
    typedMessages = [
      KICKOFF_ROW,
      GREETING_ROW,
      TYPED_ANSWER_ROW,
      TYPED_GOODBYE_ROW,
    ];
    let answerTypedRead: () => void = () => undefined;
    const typedReadAnswered = new Promise<void>((resolve) => {
      answerTypedRead = resolve;
    });
    server.use(
      getGetOnboardingInterviewMockHandler200(async () => {
        typedReads += 1;
        await typedReadAnswered;
        return {
          session_id: SESSION_ID,
          stage: "handed_off",
          is_over: true,
          voice_available: true,
        };
      }),
      getStartOnboardingInterviewMockHandler200(() => {
        typedStartCount += 1;
        return { session_id: SESSION_ID, turn_id: null, stage: "handed_off" };
      }),
    );

    render(<OnboardingPage />);
    await waitFor(() => expect(typedReads).toBe(1));
    // The latest call was read first; while the typed interview is read,
    // neither the choice nor its Skip shows.
    expect(latestReads).toBe(1);
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();

    answerTypedRead();

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(await screen.findByText(TYPED_GOODBYE)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
    expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();
  });

  it.each([
    ["has none", { status: 200, body: NO_INTERVIEW }],
    ["cannot be read", { status: 503, body: { detail: "Unavailable" } }],
    [
      "is under way",
      {
        status: 200,
        body: { ...NO_INTERVIEW, session_id: SESSION_ID },
      },
    ],
  ])(
    "shows the choice with Skip when the person's typed interview %s",
    async (_case, answer: Answer) => {
      server.use(
        http.get("/api/proxy/api/onboarding/brain-dump/interview", () => {
          typedReads += 1;
          return HttpResponse.json(answer.body ?? {}, {
            status: answer.status,
          });
        }),
      );

      render(<OnboardingPage />);

      expect(
        await screen.findByRole("button", { name: "Talk to Otto" }),
      ).toBeDefined();
      expect(
        screen.getByRole("button", { name: "Skip for now" }),
      ).toBeDefined();
      expect(typedReads).toBe(1);
      expect(typedStartCount).toBe(0);
    },
  );

  it("opens the typed interview, with no choice and no word about the microphone, where a call cannot be offered", async () => {
    fakes.denyMicrophonePermission();
    server.use(
      http.get("/api/proxy/api/onboarding/brain-dump/interview", () => {
        typedReads += 1;
        return HttpResponse.json({ ...NO_INTERVIEW, voice_available: false });
      }),
    );

    render(<OnboardingPage />);

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(
      screen.queryByText(
        "Your browser blocked the microphone, so write here instead.",
      ),
    ).toBeNull();
    expect(latestReads).toBe(1);
    expect(mints).toBe(0);
    // Not the person's choice: a later visit reads again.
    expect(
      sessionStorage.getItem(`autogpt:onboarding-interview-typing:${USER_ID}`),
    ).toBeNull();
  });

  it("keeps Skip as path B, with nothing handed off, while the interview is open", async () => {
    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Skip for now" }));

    await expectPlanStep();
    await waitFor(() =>
      expect(skipBodies).toEqual([
        expect.objectContaining({ input_mode: "skipped" }),
      ]),
    );
    expect(sessionStorage.getItem(INTRO_PATH_KEY)).toBe("B");
    expect(mints).toBe(0);
  });

  it("drops Skip once a call has taken the interview", async () => {
    latestCall = callRecord({ interview: "taken" });

    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
  });
});

describe("onboarding interview by voice: the call's language", () => {
  it("starts the call in the browser's language", async () => {
    const language = vi
      .spyOn(navigator, "language", "get")
      .mockReturnValue("es-MX");
    try {
      render(<OnboardingPage />);
      await liveCall();

      expect(JSON.parse(String(mintBodies[0]))).toEqual({ language: "es-MX" });
    } finally {
      language.mockRestore();
    }
  });

  it("sends no language when the browser names none it could be", async () => {
    const language = vi
      .spyOn(navigator, "language", "get")
      .mockReturnValue("x".repeat(36));
    try {
      render(<OnboardingPage />);
      await liveCall();

      expect(mintBodies).toEqual([""]);
    } finally {
      language.mockRestore();
    }
  });
});

describe("onboarding interview by voice: the call's room", () => {
  const AUDIO_FAILED =
    "We couldn't connect the call's audio. Try again, or type instead.";

  it("joins the call's room the start names, publishes the microphone there once, and sends no audio on the socket", async () => {
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();

    // The start asks for nothing but the browser's language: every call
    // takes its room.
    expect(mintBodies.map((body) => JSON.parse(String(body)))).toEqual([
      { language: "en-US" },
    ]);
    expect(room.url).toBe(ROOM_URL);
    expect(room.token).toBe(ROOM_TOKEN);
    // The microphone the call opened, published once, as a microphone. The
    // relay can be ready before the browser's own join settles.
    await waitFor(() => expect(room.published).toHaveLength(1));
    expect(room.publishOptions).toEqual([{ source: "microphone" }]);
    expect(fakes.getUserMedia).toHaveBeenCalledTimes(1);
    expect(socket.messages()[0]).toEqual({ type: "start", token: TOKEN });
    expect(socket.sent.every((data) => typeof data === "string")).toBe(true);
  });

  it("plays Otto's speech from the room through the player the click started", async () => {
    render(<OnboardingPage />);
    const { room } = await liveRoomCall();

    let otto: FakeRemoteTrack | undefined;
    act(() => {
      otto = room.ottoJoins();
    });

    expect(otto?.attachedTo).toHaveLength(1);
    expect(otto?.attachedTo[0]).toBeInstanceOf(HTMLAudioElement);
  });

  it.each([
    [
      "refuses",
      { name: "ConnectionError", reasonName: "NotAllowed", status: 403 },
      "refused",
    ],
    ["fails", new Error("the network is gone"), "failed"],
  ])(
    "says the call's audio could not connect, and ends the call, when LiveKit %s the join",
    async (_case, error, why) => {
      fakes.refuseRoomJoins(error);
      render(<OnboardingPage />);
      await talkToOtto();

      expect(await screen.findByText(AUDIO_FAILED)).toBeDefined();
      // The call never went live on the relay: its socket, opened beside the
      // join, closes, and its room closes now.
      expect(fakes.sockets.map((socket) => socket.readyState)).toEqual([
        WebSocket.CLOSED,
      ]);
      expect(fakes.room()?.isLeft).toBe(true);
      await waitFor(() => expect(ends).toEqual([CALL_ID]));
      expect(tracked("voice_interview_start_failed")).toEqual([
        { stage: "room", why },
      ]);
      expect(tracked("interview_started")).toEqual([]);
      expect(screen.queryByText(DIDNT_HEAR_YOU)).toBeNull();
    },
  );

  it("says the call's audio could not connect when the join takes too long", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    fakes.hangRoomJoins();
    render(<OnboardingPage />);
    await talkToOtto();
    await joiningRoom();
    await passTime(ROOM_JOIN_TIMEOUT_MS);

    expect(await screen.findByText(AUDIO_FAILED)).toBeDefined();
    // The join that never answered is let go, and so is the call's socket.
    expect(fakes.room()?.isLeft).toBe(true);
    expect(fakes.sockets.map((socket) => socket.readyState)).toEqual([
      WebSocket.CLOSED,
    ]);
    await waitFor(() => expect(ends).toEqual([CALL_ID]));
    expect(tracked("voice_interview_start_failed")).toEqual([
      { stage: "room", why: "timeout" },
    ]);
  });

  it("starts a fresh call from Talk to Otto after the audio could not connect", async () => {
    fakes.refuseRoomJoins(new Error("the network is gone"));
    render(<OnboardingPage />);
    await talkToOtto();
    expect(await screen.findByText(AUDIO_FAILED)).toBeDefined();

    fakes.joinRooms();
    const socket = await callOtto();
    ready(socket);

    expect(
      await screen.findByText("You're on the call with Otto"),
    ).toBeDefined();
    expect(mints).toBe(2);
    expect(screen.queryByText(AUDIO_FAILED)).toBeNull();
  });

  it("types instead after the audio could not connect", async () => {
    fakes.refuseRoomJoins(new Error("the network is gone"));
    render(<OnboardingPage />);
    await talkToOtto();
    expect(await screen.findByText(AUDIO_FAILED)).toBeDefined();

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));

    expect(await screen.findByText(GREETING)).toBeDefined();
  });

  it.each([["room_error"], ["vendor_error"]])(
    "says the call's audio could not connect when the relay ends it %s before it went live",
    async (reason) => {
      callStates[CALL_ID] = [callRecord({ end_reason: reason })];
      render(<OnboardingPage />);
      const socket = await callOtto();

      act(() => {
        socket.relay({ type: "ended", reason, elapsed_s: 0 });
        socket.close(1000);
      });

      expect(await screen.findByText(AUDIO_FAILED)).toBeDefined();
      expect(fakes.room()?.isLeft).toBe(true);
      // Never the ending of a call that ran, nor a wait for its words.
      expect(screen.queryByText(DIDNT_HEAR_YOU)).toBeNull();
      expect(screen.queryByText("Saving what you said")).toBeNull();
      expect(statusReads).toEqual([]);
      expect(tracked("voice_interview_start_failed")).toEqual([
        { stage: "relay", why: reason },
      ]);
      expect(tracked("interview_ended")).toEqual([]);
    },
  );

  it("leaves the room a join lets the browser into after the person moved on to typing", async () => {
    const letIn = holdRoomJoins();
    render(<OnboardingPage />);
    await talkToOtto();
    await waitFor(() => expect(fakes.room()?.token).toBe(ROOM_TOKEN));

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));
    expect(await screen.findByText(GREETING)).toBeDefined();
    act(() => letIn());

    await waitFor(() => expect(fakes.room()?.isLeft).toBe(true));
    // The call never went live on the relay: its socket closed as the person
    // moved on.
    expect(fakes.sockets.map((socket) => socket.readyState)).toEqual([
      WebSocket.CLOSED,
    ]);
    expect(tracked("voice_interview_start_failed")).toEqual([]);
  });

  it("shows Reconnecting while LiveKit gets the call's audio back, with captions still arriving", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();

    act(() => room.reconnecting());
    expect(await screen.findByText("Reconnecting…")).toBeDefined();
    act(() => socket.relay({ type: "agent_text", text: "Still with me?" }));
    expect(await screen.findByText("Still with me?")).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Hang up" }).hasAttribute("disabled"),
    ).toBe(false);
    await passTime(2_000);

    act(() => room.reconnected());
    expect(await screen.findByText("Reconnected")).toBeDefined();
    // Reported as LiveKit's reconnect after the two seconds it took, not
    // the call's socket re-attaching.
    expect(tracked("voice_interview_reconnected")).toEqual([
      { gap_s: expect.closeTo(2, 0) },
    ]);
    expect(tracked("voice_interview_resumed")).toEqual([]);
  });

  it("reports no reconnect for a room that never said it was reconnecting", async () => {
    render(<OnboardingPage />);
    const { room } = await liveRoomCall();

    act(() => room.reconnected());

    expect(screen.queryByText("Reconnecting…")).toBeNull();
    expect(tracked("voice_interview_reconnected")).toEqual([]);
  });

  it("stays in the room once the call ends, until Otto's last words have played", async () => {
    callStates[CALL_ID] = [callRecord({ interview: "taken" })];
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();
    act(() => {
      room.ottoJoins();
    });

    endCall(socket, "finished");

    // The microphone left the room with the call; the page stays to hear
    // Otto out.
    expect(room.unpublished).toHaveLength(1);
    expect(room.isLeft).toBe(false);
    act(() => room.ottoLeaves());
    expect(room.isLeft).toBe(true);
    await screen.findByRole("button", { name: "Meet your team" });
  });

  it("lets Otto's goodbye play out when he ends the call himself", async () => {
    callStates[CALL_ID] = [callRecord({ interview: "taken" })];
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();
    let otto: FakeRemoteTrack | undefined;
    act(() => {
      otto = room.ottoJoins();
    });
    const player = otto!.attachedTo[0] as HTMLAudioElement;

    endCall(socket, "finished");

    expect(player.muted).toBe(false);
    expect(room.isLeft).toBe(false);
  });

  it("stops Otto's voice the moment the person presses Hang up", async () => {
    render(<OnboardingPage />);
    const { room } = await liveRoomCall();
    let otto: FakeRemoteTrack | undefined;
    act(() => {
      otto = room.ottoJoins();
    });
    const player = otto!.attachedTo[0] as HTMLAudioElement;
    expect(player.muted).toBe(false);

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Hang up" }));

    expect(player.muted).toBe(true);
  });

  it("stops Otto's voice the moment the person chooses Type instead mid-call", async () => {
    render(<OnboardingPage />);
    const { room } = await liveRoomCall();
    let otto: FakeRemoteTrack | undefined;
    act(() => {
      otto = room.ottoJoins();
    });
    const player = otto!.attachedTo[0] as HTMLAudioElement;
    expect(player.srcObject).not.toBeNull();

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));

    expect(player.srcObject).toBeNull();
    expect(room.isLeft).toBe(true);
  });

  it("leaves the room once its wait for Otto's last words runs out", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    callStates[CALL_ID] = [callRecord({ interview: "taken" })];
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();
    act(() => {
      room.ottoJoins();
    });

    endCall(socket, "finished");
    expect(room.isLeft).toBe(false);
    await passTime(ROOM_PLAYOUT_MS);

    await waitFor(() => expect(room.isLeft).toBe(true));
  });

  it("loses the call when LiveKit cannot get its audio back, then reads what became of the words", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "client_gone" })];
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();

    act(() => room.lose());

    expect(await screen.findByText("We lost the call.")).toBeDefined();
    expect(socket.readyState).toBe(FakeWebSocket.CLOSED);
    expect(await screen.findByText("The connection dropped.")).toBeDefined();
    expect(statusReads).toContain(CALL_ID);
  });

  it("lets the call go on in the tab that took its room over", async () => {
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();

    act(() => room.lose(DISCONNECT_REASON.DUPLICATE_IDENTITY));

    expect(
      await screen.findByText(
        "Your call with Otto went on in another tab or on another device.",
      ),
    ).toBeDefined();
    expect(socket.readyState).toBe(FakeWebSocket.CLOSED);
    expect(statusReads).toEqual([]);
  });

  it.each([
    ["removed the browser", DISCONNECT_REASON.PARTICIPANT_REMOVED],
    ["deleted the room", DISCONNECT_REASON.ROOM_DELETED],
  ])(
    "shows the call's ending when the relay %s after the call ended",
    async (_case, reason) => {
      callStates[CALL_ID] = [callRecord({ interview: "taken" })];
      render(<OnboardingPage />);
      const { socket, room } = await liveRoomCall();
      act(() => {
        room.ottoJoins();
      });
      endCall(socket, "finished");

      act(() => room.lose(reason));

      await screen.findByRole("button", { name: "Meet your team" });
      expect(room.isLeft).toBe(true);
      expect(screen.queryByText("We lost the call.")).toBeNull();
    },
  );

  it.each([
    ["removes the browser", DISCONNECT_REASON.PARTICIPANT_REMOVED],
    ["deletes the room", DISCONNECT_REASON.ROOM_DELETED],
  ])(
    "waits for the socket's word when the relay %s before the call ends",
    async (_case, reason) => {
      callStates[CALL_ID] = [callRecord({ interview: "taken" })];
      render(<OnboardingPage />);
      const { socket, room } = await liveRoomCall();

      act(() => room.lose(reason));

      expect(room.isLeft).toBe(true);
      expect(screen.getByText("You're on the call with Otto")).toBeDefined();
      expect(socket.readyState).toBe(FakeWebSocket.OPEN);
      expect(screen.queryByRole("button", { name: "Rejoin" })).toBeNull();
      expect(screen.queryByText("We lost the call.")).toBeNull();
      expect(statusReads).toEqual([]);

      endCall(socket, "finished");

      await screen.findByRole("button", { name: "Meet your team" });
      expect(tracked("voice_interview_reconnected")).toEqual([]);
    },
  );

  it("keeps only its token for the call's room with the ticket, so a reload can join it again", async () => {
    render(<OnboardingPage />);
    await liveRoomCall();

    const kept = JSON.parse(sessionStorage.getItem(TICKET_KEY) ?? "{}");
    expect(kept.roomToken).toBe(ROOM_TOKEN);
    expect(kept).not.toHaveProperty("room");
    expect(JSON.stringify(kept)).not.toContain(ROOM_URL);
  });

  it("rejoins the call's room on the project the server names, with the token this tab kept, while the socket resumes", async () => {
    keepTicket(CALL_ID, ROOM_TOKEN);
    latestCall = liveRoomRecord();
    callStates[CALL_ID] = [latestCall];
    const letIn = holdRoomJoins();

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Rejoin" }));

    // The socket opens while the room's join is still under way.
    const socket = await relaySocketAfter();
    const room = await waitFor(() => {
      const made = fakes.room();
      if (!made?.token) throw new Error("No room joined yet");
      return made;
    });
    expect(room.published).toEqual([]);
    expect(room.url).toBe(ROOM_URL);
    expect(room.token).toBe(ROOM_TOKEN);
    act(() => socket.accept());
    expect(socket.messages()[0]).toEqual({ type: "resume", ticket: TICKET });
    act(() => letIn());
    await waitFor(() => expect(room.published).toHaveLength(1));
    act(() => socket.relay({ type: "resumed", gap_s: 4.1 }));
    expect(await screen.findByText("Reconnected")).toBeDefined();
    expect(mints).toBe(0);
  });

  it("joins no room address the tab's storage names on a rejoin", async () => {
    const elsewhere = "wss://elsewhere.example";
    keepTicket(CALL_ID, ROOM_TOKEN, {
      room: { url: elsewhere, token: ROOM_TOKEN },
      roomUrl: elsewhere,
      livekit_url: elsewhere,
    });
    latestCall = liveRoomRecord();
    callStates[CALL_ID] = [latestCall];

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Rejoin" }));

    await waitFor(() => expect(fakes.room()?.url).toBe(ROOM_URL));
    expect(fakes.rooms().map((room) => room.url)).toEqual([ROOM_URL]);
  });

  it("cannot rejoin a call when the server names no project for its room", async () => {
    keepTicket();
    latestCall = liveRoomRecord({ livekit_url: null });
    callStates[CALL_ID] = [latestCall];

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Rejoin" }));

    expect(
      await screen.findByText(
        "Your call with Otto is still going in another tab or on another device.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Rejoin" })).toBeNull();
    expect(screen.getByRole("button", { name: "End that call" })).toBeDefined();
    expect(fakes.getUserMedia).not.toHaveBeenCalled();
    expect(fakes.sockets).toEqual([]);
    expect(fakes.rooms()).toEqual([]);
  });

  it("offers no Rejoin for a call this tab kept no room token for", async () => {
    keepTicket(CALL_ID, null);
    latestCall = liveRoomRecord();
    callStates[CALL_ID] = [latestCall];

    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "End that call" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Rejoin" })).toBeNull();
    expect(fakes.rooms()).toEqual([]);
  });

  it("offers Rejoin again when the call's room cannot be joined after a reload", async () => {
    keepTicket(CALL_ID, ROOM_TOKEN);
    latestCall = liveRoomRecord();
    callStates[CALL_ID] = [latestCall];
    fakes.refuseRoomJoins(new Error("the network is gone"));

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Rejoin" }));

    await waitFor(() => expect(fakes.rooms()).toHaveLength(1));
    expect(await screen.findByRole("button", { name: "Rejoin" })).toBeDefined();
    // The socket that opened alongside the join is let go with it.
    expect(fakes.sockets).toHaveLength(1);
    expect(fakes.sockets[0].readyState).toBe(FakeWebSocket.CLOSED);
    // A rejoin is no start: nothing was spent, and nothing ended.
    expect(tracked("voice_interview_start_failed")).toEqual([]);
    expect(ends).toEqual([]);
  });

  it("offers Rejoin again when the room fails after the socket resumed the call", async () => {
    keepTicket(CALL_ID, ROOM_TOKEN);
    latestCall = liveRoomRecord();
    callStates[CALL_ID] = [latestCall];
    const letIn = holdRoomJoins();

    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Rejoin" }));
    const socket = await relaySocketAfter();
    act(() => socket.accept());
    act(() => socket.relay({ type: "resumed", gap_s: 2.5 }));
    expect(await screen.findByText("Reconnected")).toBeDefined();

    fakes.refuseRoomJoins(new Error("the network is gone"));
    act(() => letIn());

    expect(
      await screen.findByText("Your call with Otto is still going."),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Rejoin" })).toBeDefined();
    expect(socket.readyState).toBe(FakeWebSocket.CLOSED);
  });

  it("takes the microphone out of the room as soon as the person hangs up", async () => {
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Hang up" }));

    expect(room.unpublished).toHaveLength(1);
    expect(socket.messages().filter((m) => m.type === "hangup")).toEqual([
      { type: "hangup" },
    ]);
  });

  it("leaves the room when the person types instead", async () => {
    render(<OnboardingPage />);
    const { room } = await liveRoomCall();

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(room.isLeft).toBe(true);
  });

  it("leaves the room when the step goes away mid-call", async () => {
    const { unmount } = render(<OnboardingPage />);
    const { room } = await liveRoomCall();

    unmount();

    expect(room.isLeft).toBe(true);
  });
});

describe("onboarding interview by voice: the ending screens", () => {
  const FIRST_TASK = "Sort the order emails each morning";

  const DETAILS: InterviewDetails = {
    business: "Fernbrook Gardens",
    role: "owner",
    team: "a crew of six",
    time_sinks: ["quotes", "chasing invoices"],
    tools: ["QuickBooks"],
    topics: ["work", "team"],
  };

  function reviewCall(ending: string, overrides: Partial<CallRecord> = {}) {
    return callRecord({
      status: "transcribed",
      hand_off: null,
      ending,
      details: DETAILS,
      ...overrides,
    });
  }

  it.each([
    ["names no ending", null],
    ["names an ending this code dropped", "09-first-task"],
  ])(
    "asks Is this you? after a call whose record %s, as after any call",
    async (_case, ending) => {
      callStates[CALL_ID] = [
        callRecord({
          status: "transcribed",
          hand_off: null,
          ending,
          details: DETAILS,
          first_task: FIRST_TASK,
        }),
      ];
      render(<OnboardingPage />);
      const socket = await liveCall();

      endCall(socket, "finished");

      expect(await screen.findByText("Is this you?")).toBeDefined();
      expect(screen.queryByText(FIRST_TASK)).toBeNull();
      expect(screen.queryByTestId("step-plan")).toBeNull();
      expect(finishes).toEqual([]);
    },
  );

  it("shows a finished call's ending with nothing to confirm, not going on, when the step opens on it", async () => {
    latestCall = callRecord({ interview: "taken" });
    render(<OnboardingPage />);

    const meet = await screen.findByRole("button", { name: "Meet your team" });
    expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();
    expect(screen.queryByTestId("step-plan")).toBeNull();

    await userEvent.setup().click(meet);

    await expectPlanStep();
  });

  it("fills in what Otto has heard while the person talks, then confirms it with their change", async () => {
    callStates[CALL_ID] = [reviewCall("02-profile-card")];
    render(<OnboardingPage />);
    const socket = await liveCall();
    const user = userEvent.setup();

    act(() =>
      socket.relay({
        type: "details",
        details: { business: "Fernbrook Gardens" },
      }),
    );

    expect(await screen.findByText("What Otto has heard so far")).toBeDefined();
    expect(screen.getByText("Fernbrook Gardens")).toBeDefined();
    expectHiddenFromReplay("Your profile");

    endCall(socket, "finished");

    await user.click(
      await screen.findByRole("button", { name: "Edit who you work with" }),
    );
    expectHiddenFromReplay("Your profile");
    const team = screen.getByRole("textbox", { name: "Who you work with" });
    await user.clear(team);
    await user.type(team, "just me");
    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(JSON.parse(finishBodies[0])).toEqual({
      confirmed: true,
      corrections:
        "Not right: Who you work with: a crew of six\nAlso: Who you work with: just me",
      profile: expect.objectContaining({ team: "just me" }),
    });
  });

  it("keeps a live-closed card editable while its plan builds, and leads on at once when nothing changed, saying only that the profile was confirmed", async () => {
    callStates[CALL_ID] = [
      callRecord({
        ending: "02-profile-card",
        details: DETAILS,
        interview: "taken",
      }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();

    endCall(socket, "finished");

    const confirm = await screen.findByRole("button", { name: "That's me" });
    expect(screen.getByText("Is this you?")).toBeDefined();
    expect(screen.queryByText("Here's what Otto has")).toBeNull();
    expect(
      screen.getByRole("button", { name: "Edit who you work with" }),
    ).toBeDefined();

    await userEvent.setup().click(confirm);

    await expectPlanStep();
    // Handed off as it closed: it leads on at once, telling the server
    // only that the profile was confirmed.
    await waitFor(() => expect(finishes).toEqual([CALL_ID]));
    expect(finishBodies).toEqual(['{"confirmed":true}']);
  });

  it("sends a live-closed card's edits as a correction, keeping the card up while the build is not ready", async () => {
    callStates[CALL_ID] = [
      callRecord({
        ending: "02-profile-card",
        details: DETAILS,
        interview: "taken",
      }),
    ];
    let notReady = 2;
    server.use(
      http.post(`${VOICE}/:callId/finish`, async ({ params, request }) => {
        finishes.push(String(params.callId));
        finishBodies.push(await request.text());
        if (notReady-- > 0) {
          return HttpResponse.json(
            { detail: { code: "take_not_ready" } },
            { status: 409 },
          );
        }
        return HttpResponse.json(ACCEPTED);
      }),
    );
    render(<OnboardingPage />);
    const socket = await liveCall();
    const user = userEvent.setup();

    endCall(socket, "finished");
    await user.click(
      await screen.findByRole("button", { name: "Edit who you work with" }),
    );
    const team = screen.getByRole("textbox", { name: "Who you work with" });
    await user.clear(team);
    await user.type(team, "just me");
    await user.click(screen.getByRole("button", { name: "That's me" }));

    // While the build is not ready the card stays, with the edit on it.
    await waitFor(() => expect(finishes.length).toBeGreaterThan(0));
    expect(screen.getByText("just me")).toBeDefined();
    await expectPlanStep();
    const corrections =
      "Not right: Who you work with: a crew of six\nAlso: Who you work with: just me";
    const profile = expect.objectContaining({ team: "just me" });
    expect(finishBodies.map((body) => JSON.parse(body))).toEqual([
      { corrections, profile, confirmed: true },
      { corrections, profile, confirmed: true },
      { corrections, profile, confirmed: true },
    ]);
  });

  it("stops waiting for the build after a while, and offers going on without the edits", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    callStates[CALL_ID] = [
      callRecord({
        ending: "02-profile-card",
        details: DETAILS,
        interview: "taken",
      }),
    ];
    server.use(
      http.post(`${VOICE}/:callId/finish`, ({ params }) => {
        finishes.push(String(params.callId));
        return HttpResponse.json(
          { detail: { code: "take_not_ready" } },
          { status: 409 },
        );
      }),
    );
    render(<OnboardingPage />);
    const socket = await liveCall();
    const user = userEvent.setup();

    endCall(socket, "finished");
    await user.click(
      await screen.findByRole("button", { name: "Edit who you work with" }),
    );
    const team = screen.getByRole("textbox", { name: "Who you work with" });
    await user.clear(team);
    await user.type(team, "just me");
    await user.click(screen.getByRole("button", { name: "That's me" }));
    await waitFor(() => expect(finishes.length).toBeGreaterThan(0));
    expect(screen.queryByRole("alert")).toBeNull();

    await passTime(FINISH_WAIT_MS);

    expect(await screen.findByRole("alert")).toBeDefined();
    // The card stays, with the edit, and the build is asked for no more.
    expect(screen.getByText("just me")).toBeDefined();
    const asked = finishes.length;
    await passTime(1_000);
    expect(finishes.length).toBe(asked);
    await user.click(
      screen.getByRole("button", { name: "Continue without my changes" }),
    );
    await expectPlanStep();
  });

  it("offers going on without the edits when their correction is refused", async () => {
    callStates[CALL_ID] = [
      callRecord({
        ending: "02-profile-card",
        details: DETAILS,
        interview: "taken",
      }),
    ];
    server.use(
      http.post(`${VOICE}/:callId/finish`, async ({ params, request }) => {
        finishes.push(String(params.callId));
        finishBodies.push(await request.text());
        return HttpResponse.json(
          { detail: "Too many", retry_after_seconds: 600 },
          { status: 429, headers: { "Retry-After": "600" } },
        );
      }),
    );
    render(<OnboardingPage />);
    const socket = await liveCall();
    const user = userEvent.setup();

    endCall(socket, "finished");
    await user.click(
      await screen.findByRole("button", { name: "Edit your tools" }),
    );
    await user.type(screen.getByRole("textbox", { name: "Your tools" }), "!");
    await user.click(screen.getByRole("button", { name: "That's me" }));

    expect(await screen.findByRole("alert")).toBeDefined();
    // The card stays, with the edit, beside the way on without it.
    expect(screen.getByRole("button", { name: "That's me" })).toBeDefined();
    await user.click(
      screen.getByRole("button", { name: "Continue without my changes" }),
    );

    await expectPlanStep();
    expect(finishes).toEqual([CALL_ID]);
    expect(tracked("ending_action")).toContainEqual({
      mode: "voice",
      ending: "team",
      action: "without_changes",
    });
  });

  it("saves a card row's edit on Enter, keeping the change", async () => {
    callStates[CALL_ID] = [reviewCall("02-profile-card")];
    render(<OnboardingPage />);
    const socket = await liveCall();
    const user = userEvent.setup();

    endCall(socket, "finished");
    await user.click(
      await screen.findByRole("button", { name: "Edit who you work with" }),
    );
    const team = screen.getByRole("textbox", { name: "Who you work with" });
    await user.clear(team);
    await user.type(team, "just me{Enter}");

    expect(
      screen.queryByRole("textbox", { name: "Who you work with" }),
    ).toBeNull();
    expect(screen.getByText("just me")).toBeDefined();
    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(JSON.parse(finishBodies[0])).toEqual({
      confirmed: true,
      corrections:
        "Not right: Who you work with: a crew of six\nAlso: Who you work with: just me",
      profile: expect.objectContaining({ team: "just me" }),
    });
  });

  it("puts a card row back as it was on Escape", async () => {
    callStates[CALL_ID] = [reviewCall("02-profile-card")];
    render(<OnboardingPage />);
    const socket = await liveCall();
    const user = userEvent.setup();

    endCall(socket, "finished");
    await user.click(
      await screen.findByRole("button", { name: "Edit who you work with" }),
    );
    const team = screen.getByRole("textbox", { name: "Who you work with" });
    await user.clear(team);
    await user.type(team, "just me{Escape}");

    expect(
      screen.queryByRole("textbox", { name: "Who you work with" }),
    ).toBeNull();
    expect(screen.getByText("a crew of six")).toBeDefined();
    expect(screen.queryByText("just me")).toBeNull();
    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(finishBodies).toEqual(['{"confirmed":true}']);
  });

  it.each([
    { tools: "QuickBooks" },
    { business: "Fernbrook Gardens", customers: ["garden centres"] },
  ])("ignores a details message of another shape", async (details) => {
    render(<OnboardingPage />);
    const socket = await liveCall();

    act(() => socket.relay({ type: "details", details }));

    act(() => socket.relay({ type: "agent_text", text: "Tell me more." }));
    expect(await screen.findByText("Tell me more.")).toBeDefined();
    expect(screen.queryByText("QuickBooks")).toBeNull();
    expect(screen.queryByText("Fernbrook Gardens")).toBeNull();
  });

  it.each(["02-profile-card"])(
    "keeps Meet your team for a %s call whose details did not come",
    async (ending) => {
      callStates[CALL_ID] = [reviewCall(ending, { details: null })];
      render(<OnboardingPage />);
      const socket = await liveCall();

      endCall(socket, "finished");

      expect(
        await screen.findByRole("button", { name: "Meet your team" }),
      ).toBeDefined();
    },
  );

  it("offers no ending picker and sends no pick, for the call or the typed interview after it", async () => {
    localStorage.setItem(
      "autogpt:onboarding-ending-pick:voice",
      "02-profile-card",
    );
    render(<OnboardingPage />);

    await screen.findByRole("button", { name: "Talk to Otto" });
    expect(screen.queryByText("Ending (testers)")).toBeNull();
    const socket = await liveCall();
    expect(JSON.parse(String(mintBodies[0]))).toEqual({ language: "en-US" });

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(screen.queryByText("Ending (testers)")).toBeNull();
    expect(socket.readyState).toBe(FakeWebSocket.CLOSED);
  });
});

describe("onboarding interview by voice: starting over", () => {
  const FIRST_TASK = "Sort the order emails each morning";
  const DETAILS: InterviewDetails = {
    business: "Fernbrook Gardens",
    role: "owner",
    team: "a crew of six",
    time_sinks: ["quotes"],
    tools: ["QuickBooks"],
    topics: ["work", "team"],
  };

  // The person comes back to a call that took their interview.
  function returnsToTakenCall(overrides: Partial<CallRecord> = {}) {
    latestCall = callRecord({ interview: "taken", ...overrides });
    callStates[CALL_ID] = [latestCall];
  }

  async function openStartOver() {
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Start over" }));
    return screen.getByRole("group", { name: "Start over" });
  }

  it("offers Start over under Meet your team after a call, with both ways in place and Never mind back", async () => {
    returnsToTakenCall();
    render(<OnboardingPage />);

    const ways = await openStartOver();

    expect(ways.textContent).toContain(
      "Your plan is rebuilt from the new conversation.",
    );
    expect(screen.getByRole("button", { name: "Call again" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();
    expect(tracked("ending_action")).toEqual([
      { mode: "voice", ending: "team", action: "start_over" },
    ]);
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Never mind" }));
    expect(screen.queryByRole("group", { name: "Start over" })).toBeNull();
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(mints).toBe(0);
  });

  it("starts a new call that asks the server to start over", async () => {
    returnsToTakenCall();
    render(<OnboardingPage />);

    await openStartOver();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Call again" }));

    await waitFor(() => expect(mints).toBe(1));
    expect(JSON.parse(String(mintBodies[0]))).toEqual({
      start_over: true,
      start_over_from: CALL_ID,
      language: "en-US",
    });
    expect(tracked("ending_action").map((event) => event?.action)).toEqual([
      "start_over",
      "call_again",
    ]);
  });

  it("asks the server to start over by call only once the microphone is allowed", async () => {
    returnsToTakenCall();
    const prompt = fakes.holdMicrophone();
    render(<OnboardingPage />);

    await openStartOver();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Call again" }));
    await waitFor(() => expect(fakes.getUserMedia).toHaveBeenCalled());
    expect(mints).toBe(0);

    act(() => prompt.allow());

    await waitFor(() => expect(mints).toBe(1));
    expect(JSON.parse(String(mintBodies[0]))).toEqual({
      start_over: true,
      start_over_from: CALL_ID,
      language: "en-US",
    });
  });

  it.each([
    [
      "NotAllowedError",
      "Your browser blocked the microphone, so the call didn't start. Allow the microphone in your browser's site settings and call again, or type instead.",
    ],
    [
      "NotFoundError",
      "We couldn't open your microphone, so the call didn't start. Check that it's connected and no other app is using it, then call again, or type instead.",
    ],
  ])(
    "keeps the call's ending and sends no start-over when the microphone is refused with %s",
    async (refusal, message) => {
      returnsToTakenCall();
      const prompt = fakes.holdMicrophone();
      render(<OnboardingPage />);

      await openStartOver();
      await userEvent
        .setup()
        .click(screen.getByRole("button", { name: "Call again" }));
      await waitFor(() => expect(fakes.getUserMedia).toHaveBeenCalled());

      act(() => prompt.refuse(refusal));

      expect((await screen.findByRole("alert")).textContent).toBe(message);
      expect(
        screen.getByRole("button", { name: "Meet your team" }),
      ).toBeDefined();
      expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();
      expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();
      expect(mints).toBe(0);
      expect(ends).toEqual([]);
    },
  );

  it("returns to the typed ending and sends no start-over when the microphone is refused for a call asked for from it", async () => {
    server.use(
      http.get("/api/proxy/api/onboarding/brain-dump/interview", () =>
        HttpResponse.json({
          ...NO_INTERVIEW,
          session_id: SESSION_ID,
          stage: "handed_off",
          is_over: true,
        }),
      ),
      getStartOnboardingInterviewMockHandler200(() => ({
        session_id: SESSION_ID,
        turn_id: null,
        stage: "handed_off",
      })),
    );
    typedMessages = [KICKOFF_ROW, GREETING_ROW, TYPED_ANSWER_ROW];
    const prompt = fakes.holdMicrophone();
    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    await openStartOver();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Call again" }));
    await waitFor(() => expect(fakes.getUserMedia).toHaveBeenCalled());

    act(() => prompt.refuse("NotFoundError"));

    expect(
      await screen.findByText(
        "We couldn't open your microphone, so the call didn't start. Check that it's connected and no other app is using it, then call again, or type instead.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(mints).toBe(0);
  });

  it("opens a fresh typed interview that asks the server to start over", async () => {
    returnsToTakenCall();
    // Typed into the interview being set aside, and never sent.
    sessionStorage.setItem(
      `autogpt:chat-draft:${USER_ID}:onboarding-interview`,
      "Half an answer",
    );
    const typedBodies: string[] = [];
    server.use(
      http.post(
        "/api/proxy/api/onboarding/brain-dump/interview",
        async ({ request }) => {
          typedBodies.push(await request.text());
          return HttpResponse.json({
            session_id: SESSION_ID,
            turn_id: null,
            stage: null,
          });
        },
      ),
    );
    render(<OnboardingPage />);

    await openStartOver();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));

    const box = await screen.findByPlaceholderText("Type your answer…");
    expect((box as HTMLTextAreaElement).value).toBe("");
    expect(typedBodies.map((body) => JSON.parse(body))).toEqual([
      {
        screen_ending: "02-profile-card",
        start_over: true,
        start_over_from: CALL_ID,
      },
    ]);
    expect(mints).toBe(0);
  });

  it("keeps the call's ending, with why, when a start-over by call is refused, and offers no Skip", async () => {
    returnsToTakenCall();
    refuseCallStartOnce({
      status: 429,
      body: { detail: { message: "later", retry_after_seconds: 1200 } },
    });
    render(<OnboardingPage />);

    await openStartOver();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Call again" }));

    expect((await screen.findByRole("alert")).textContent).toBe(
      "You can call Otto again in 20 minutes. Typing works right now.",
    );
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(mints).toBe(1);
  });

  it("keeps the call's ending, with why, when a start-over by typing is refused", async () => {
    returnsToTakenCall();
    refuseTypedStartOnce({
      status: 503,
      body: { detail: { message: "later", retry_after_seconds: 30 } },
    });
    render(<OnboardingPage />);

    await openStartOver();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));

    expect((await screen.findByRole("alert")).textContent).toBe(
      "Otto can't chat right now. Your progress is saved; try again in a minute.",
    );
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByPlaceholderText("Type your answer…")).toBeNull();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
  });

  it("starts a call over a typed interview that is over", async () => {
    server.use(
      http.get("/api/proxy/api/onboarding/brain-dump/interview", () =>
        HttpResponse.json({
          ...NO_INTERVIEW,
          session_id: SESSION_ID,
          stage: "handed_off",
          is_over: true,
        }),
      ),
      getStartOnboardingInterviewMockHandler200(() => ({
        session_id: SESSION_ID,
        turn_id: null,
        stage: "handed_off",
      })),
    );
    typedMessages = [KICKOFF_ROW, GREETING_ROW, TYPED_ANSWER_ROW];
    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    await openStartOver();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Call again" }));

    await waitFor(() => expect(mints).toBe(1));
    expect(JSON.parse(String(mintBodies[0]))).toEqual({
      start_over: true,
      start_over_from: SESSION_ID,
      language: "en-US",
    });
    expect(tracked("ending_action")).toEqual([
      { mode: "text", ending: "team", action: "start_over" },
      { mode: "text", ending: "team", action: "call_again" },
    ]);
  });

  it("returns to the typed ending, with why, when a call asked for from it is refused", async () => {
    server.use(
      http.get("/api/proxy/api/onboarding/brain-dump/interview", () =>
        HttpResponse.json({
          ...NO_INTERVIEW,
          session_id: SESSION_ID,
          stage: "handed_off",
          is_over: true,
        }),
      ),
      getStartOnboardingInterviewMockHandler200(() => ({
        session_id: SESSION_ID,
        turn_id: null,
        stage: "handed_off",
      })),
    );
    typedMessages = [KICKOFF_ROW, GREETING_ROW, TYPED_ANSWER_ROW];
    refuseCallStartOnce({
      status: 429,
      body: { detail: { message: "later", retry_after_seconds: 1200 } },
    });
    render(<OnboardingPage />);

    expect(
      await screen.findByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    await openStartOver();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Call again" }));

    expect((await screen.findByRole("alert")).textContent).toBe(
      "You can call Otto again in 20 minutes. Typing works right now.",
    );
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Skip for now" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
  });

  it.each([["02-profile-card", "Here's what Otto has", "QuickBooks"]])(
    "returns to a handed-off %s call with no corrections left read-only, and Continue leads on with no finish",
    async (ending, heading, shown) => {
      returnsToTakenCall({ ending, details: DETAILS, first_task: FIRST_TASK });
      render(<OnboardingPage />);

      expect(
        await screen.findByRole("region", { name: heading }),
      ).toBeDefined();
      expect(screen.getByText(shown)).toBeDefined();
      expect(screen.queryByRole("textbox")).toBeNull();
      expect(screen.queryByRole("button", { name: /^Edit / })).toBeNull();
      expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();

      await userEvent
        .setup()
        .click(screen.getByRole("button", { name: "Continue" }));

      await expectPlanStep();
      expect(finishes).toEqual([]);
    },
  );

  it("falls back to Meet your team for a handed-off card whose details are gone", async () => {
    returnsToTakenCall({ ending: "02-profile-card", details: null });
    render(<OnboardingPage />);

    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Meet your team" }));

    await expectPlanStep();
    expect(finishes).toEqual([]);
  });
});

describe("onboarding interview by voice: the call's progress", () => {
  const HEARD: InterviewDetails = {
    business: "Fernbrook Gardens",
    role: "owner",
    team: "a crew of six",
    time_sinks: ["quotes"],
    tools: ["QuickBooks"],
    topics: ["work", "team"],
  };

  function confirmableCall() {
    return callRecord({
      status: "transcribed",
      hand_off: null,
      ending: "02-profile-card",
      details: HEARD,
    });
  }

  function profile() {
    return screen.getByRole("region", { name: "Your profile" });
  }

  // Found again on each try: the panel's section changes as it moves from
  // what Otto has heard to Is this you?.
  function inProfile(find: (panel: HTMLElement) => HTMLElement) {
    return waitFor(() => find(profile()));
  }

  function meter() {
    return screen.queryByRole("group", { name: /topics covered$/ });
  }

  describe("on a wide screen", () => {
    beforeEach(() => setScreenWidth(DESKTOP_WIDTH));

    it("shows no profile on the call's choice screen", async () => {
      render(<OnboardingPage />);

      await screen.findByRole("button", { name: "Talk to Otto" });

      expect(screen.queryByRole("region", { name: "Your profile" })).toBeNull();
      expect(meter()).toBeNull();
    });

    it("puts the panel beside the call and fills its rows as the details arrive", async () => {
      render(<OnboardingPage />);
      const socket = await liveCall();

      expect(
        within(profile()).getByText("What Otto has heard so far"),
      ).toBeDefined();
      expect(within(profile()).queryByText("Fernbrook Gardens")).toBeNull();
      expect(meter()).toBeNull();
      expectHiddenFromReplay("Your profile");

      act(() =>
        socket.relay({
          type: "details",
          details: { business: "Fernbrook Gardens", topics: ["work"] },
        }),
      );
      expect(
        await inProfile((panel) =>
          within(panel).getByText("Fernbrook Gardens"),
        ),
      ).toBeDefined();

      act(() => socket.relay({ type: "details", details: HEARD }));
      expect(
        await inProfile((panel) => within(panel).getByText("a crew of six")),
      ).toBeDefined();
      // One profile: the panel, and no card under the call.
      expect(
        screen.getAllByRole("region", { name: "Your profile" }),
      ).toHaveLength(1);
      expect(screen.getByRole("button", { name: "Hang up" })).toBeDefined();
    });

    it("asks Is this you? in the panel once the call ends, with one That's me and no second card", async () => {
      callStates[CALL_ID] = [confirmableCall()];
      render(<OnboardingPage />);
      const socket = await liveCall();

      endCall(socket, "finished");

      expect(
        await inProfile((panel) => within(panel).getByText("Is this you?")),
      ).toBeDefined();
      expect(
        screen.getAllByRole("region", { name: "Your profile" }),
      ).toHaveLength(1);
      expect(screen.getAllByRole("button", { name: "That's me" })).toHaveLength(
        1,
      );
      expect(
        screen.queryByRole("button", { name: "Meet your team" }),
      ).toBeNull();
      // An empty slot can be added to, as on the typed panel.
      expect(
        within(profile()).getByRole("button", { name: "Add your customers" }),
      ).toBeDefined();
      expect(screen.getByRole("button", { name: "Start over" })).toBeDefined();
    });

    it("sends an edited row as the correction when the person confirms", async () => {
      callStates[CALL_ID] = [confirmableCall()];
      render(<OnboardingPage />);
      const socket = await liveCall();
      const user = userEvent.setup();

      endCall(socket, "finished");
      await user.click(
        await inProfile((panel) =>
          within(panel).getByRole("button", {
            name: "Edit who you work with",
          }),
        ),
      );
      const team = screen.getByRole("textbox", { name: "Who you work with" });
      await user.clear(team);
      await user.type(team, "just me");
      await user.click(screen.getByRole("button", { name: "That's me" }));

      await expectPlanStep();
      expect(finishes).toEqual([CALL_ID]);
      expect(JSON.parse(finishBodies[0])).toEqual({
        confirmed: true,
        corrections:
          "Not right: Who you work with: a crew of six\nAlso: Who you work with: just me",
        profile: expect.objectContaining({ team: "just me" }),
      });
    });

    it("shows a failed finish in the panel, with the way on without the edits", async () => {
      // Handed off as it closed: going on without the edits sends nothing.
      callStates[CALL_ID] = [
        callRecord({
          ending: "02-profile-card",
          details: HEARD,
          interview: "taken",
        }),
      ];
      server.use(
        http.post(`${VOICE}/:callId/finish`, async ({ params, request }) => {
          finishes.push(String(params.callId));
          finishBodies.push(await request.text());
          return HttpResponse.json(
            { detail: "Too many", retry_after_seconds: 600 },
            { status: 429, headers: { "Retry-After": "600" } },
          );
        }),
      );
      render(<OnboardingPage />);
      const socket = await liveCall();
      const user = userEvent.setup();

      endCall(socket, "finished");
      await user.click(
        await inProfile((panel) =>
          within(panel).getByRole("button", {
            name: "Edit your tools",
          }),
        ),
      );
      await user.type(screen.getByRole("textbox", { name: "Your tools" }), "!");
      await user.click(screen.getByRole("button", { name: "That's me" }));

      expect(
        await inProfile((panel) => within(panel).getByRole("alert")),
      ).toBeDefined();
      expect(screen.getAllByRole("alert")).toHaveLength(1);
      await user.click(
        within(profile()).getByRole("button", {
          name: "Continue without my changes",
        }),
      );

      await expectPlanStep();
      expect(finishes).toEqual([CALL_ID]);
    });

    it("lets Is this you? grow past the window with That's me held at its bottom, and Start over under the transcript", async () => {
      callStates[CALL_ID] = [confirmableCall()];
      render(<OnboardingPage />);
      const socket = await liveCall();
      act(() => socket.relay({ type: "agent_text", text: "Hi, I'm Otto." }));

      endCall(socket, "finished");

      const title = await inProfile((panel) =>
        within(panel).getByText("Is this you?"),
      );
      expect(title.className).toContain("text-body");
      expect(title.className).not.toContain("text-caption");
      const rows = screen.getByTestId("profile-panel-rows");
      expect(rows.className).not.toContain("overflow-y-auto");
      const panel = screen.getByTestId("call-side-panel");
      expect(panel.className).not.toContain("overflow-y-auto");
      expect(panel.className).not.toContain("max-h-full");
      const footer = within(profile()).getByTestId("profile-card-footer");
      expect(footer.className).toContain("sticky");
      expect(footer.className).toContain("bottom-0");
      expect(
        within(footer).getByRole("button", { name: "That's me" }),
      ).toBeDefined();
      const captions = screen.getByRole("log", { name: "Call captions" });
      const startOver = screen.getByRole("button", { name: "Start over" });
      expect(precedes(captions, startOver)).toBe(true);
      expect(precedes(screen.getByText(/^That's everything/), startOver)).toBe(
        true,
      );
    });

    it("keeps What Otto has heard so far a step smaller than Is this you?", async () => {
      render(<OnboardingPage />);
      await liveCall();

      const title = within(profile()).getByText("What Otto has heard so far");
      expect(title.className).toContain("text-caption");
    });

    it("shows no panel on the ending of a call that heard nothing", async () => {
      callStates[CALL_ID] = [
        callRecord({
          status: "failed",
          end_reason: "user_hangup",
          hand_off: {
            status: "failed",
            input_mode: "typed",
            error_code: "no_usable_speech",
          },
        }),
      ];
      render(<OnboardingPage />);
      const socket = await liveCall();
      expect(profile()).toBeDefined();

      endCall(socket, "user_hangup");

      expect(await screen.findByText(DIDNT_HEAR_YOU)).toBeDefined();
      expect(screen.queryByRole("region", { name: "Your profile" })).toBeNull();
    });
  });

  describe("on a narrow screen", () => {
    beforeEach(() => setScreenWidth(PHONE_WIDTH));

    it("shows the meter above Hang up during the call, counting the topics covered, and no panel", async () => {
      render(<OnboardingPage />);
      const socket = await liveCall();

      const line = meter();
      expect(line).not.toBeNull();
      expect(line!.getAttribute("aria-label")).toBe("0 of 5 topics covered");
      expect(
        precedes(line!, screen.getByRole("button", { name: "Hang up" })),
      ).toBe(true);
      expect(within(line!).queryByRole("button")).toBeNull();
      expect(screen.queryByRole("region", { name: "Your profile" })).toBeNull();

      act(() => socket.relay({ type: "details", details: HEARD }));

      await waitFor(() =>
        expect(meter()!.getAttribute("aria-label")).toBe(
          "2 of 5 topics covered",
        ),
      );
      expect(screen.queryByText("Fernbrook Gardens")).toBeNull();
    });

    it("asks Is this you? on the card once the call ends, without the meter", async () => {
      callStates[CALL_ID] = [confirmableCall()];
      render(<OnboardingPage />);
      const socket = await liveCall();

      endCall(socket, "finished");

      expect(
        await inProfile((panel) => within(panel).getByText("Is this you?")),
      ).toBeDefined();
      // The card: all five rows, each to put right or add to.
      expect(within(profile()).getAllByRole("term")).toHaveLength(5);
      expect(within(profile()).getByText("Not yet")).toBeDefined();
      expect(
        within(profile()).getByRole("button", { name: "Add your customers" }),
      ).toBeDefined();
      // That's me is held at the bottom of the window as the card runs on.
      const footer = within(profile()).getByTestId("profile-card-footer");
      expect(footer.className).toContain("sticky");
      expect(
        within(footer).getByRole("button", { name: "That's me" }),
      ).toBeDefined();
      expect(within(profile()).getByText("Is this you?").className).toContain(
        "text-body",
      );
      expect(screen.getAllByRole("button", { name: "That's me" })).toHaveLength(
        1,
      );
      expect(meter()).toBeNull();
    });

    it("sends a row added on the card as an addition, with the rows", async () => {
      callStates[CALL_ID] = [confirmableCall()];
      render(<OnboardingPage />);
      const socket = await liveCall();
      const user = userEvent.setup();

      endCall(socket, "finished");
      await user.click(
        await inProfile((panel) =>
          within(panel).getByRole("button", { name: "Add your customers" }),
        ),
      );
      await user.type(
        screen.getByRole("textbox", { name: "Your customers" }),
        "local homeowners{Enter}",
      );
      await user.click(screen.getByRole("button", { name: "That's me" }));

      await expectPlanStep();
      expect(finishes).toEqual([CALL_ID]);
      expect(JSON.parse(finishBodies[0])).toEqual({
        confirmed: true,
        corrections: "Also: Your customers: local homeowners",
        profile: {
          work: "Fernbrook Gardens, owner",
          customers: "local homeowners",
          team: "a crew of six",
          time: "quotes",
          tools: "QuickBooks",
        },
      });
    });
  });

  describe("editing a row on the phone's card", () => {
    beforeEach(() => setScreenWidth(PHONE_WIDTH));

    it("saves with Save under the field and marks the row Updated until it is confirmed", async () => {
      callStates[CALL_ID] = [confirmableCall()];
      render(<OnboardingPage />);
      const socket = await liveCall();
      const user = userEvent.setup();
      endCall(socket, "finished");

      await user.click(
        await inProfile((panel) =>
          within(panel).getByRole("button", { name: "Edit your tools" }),
        ),
      );
      const tools = screen.getByRole("textbox", { name: "Your tools" });
      expect(tools.className).toContain("text-body-lg");
      expect(screen.queryByText(/Enter to keep/)).toBeNull();
      await user.type(tools, ", Square");
      await user.click(screen.getByRole("button", { name: "Save" }));

      expect(within(profile()).getByText("QuickBooks, Square")).toBeDefined();
      expect(within(profile()).getByText("Updated")).toBeDefined();

      await user.click(
        within(profile()).getByRole("button", {
          name: "Edit who you work with",
        }),
      );
      await user.type(
        screen.getByRole("textbox", { name: "Who you work with" }),
        "!",
      );
      await user.click(screen.getByRole("button", { name: "Cancel" }));

      expect(within(profile()).getAllByText("Updated")).toHaveLength(1);
      expect(within(profile()).getByText("a crew of six")).toBeDefined();
    });
  });

  describe("crossing 1024 px", () => {
    it("keeps the same call when the screen narrows and widens mid-call", async () => {
      setScreenWidth(DESKTOP_WIDTH);
      render(<OnboardingPage />);
      const { socket, room } = await liveRoomCall();
      const hangUp = screen.getByRole("button", { name: "Hang up" });
      act(() => socket.relay({ type: "details", details: HEARD }));
      await inProfile((panel) => within(panel).getByText("a crew of six"));

      setScreenWidth(PHONE_WIDTH);

      expect(meter()).not.toBeNull();
      expect(screen.queryByRole("region", { name: "Your profile" })).toBeNull();
      // The very same call on screen: not mounted again.
      expect(screen.getByRole("button", { name: "Hang up" })).toBe(hangUp);
      expect(screen.getByText("You're on the call with Otto")).toBeDefined();

      setScreenWidth(DESKTOP_WIDTH);

      expect(within(profile()).getByText("a crew of six")).toBeDefined();
      expect(screen.getByRole("button", { name: "Hang up" })).toBe(hangUp);
      expect(mints).toBe(1);
      expect(fakes.socket()).toBe(socket);
      expect(socket.readyState).toBe(FakeWebSocket.OPEN);
      expect(fakes.joinedRooms()).toHaveLength(1);
      expect(room.isLeft).toBe(false);

      await userEvent.setup().click(hangUp);

      expect(socket.messages().filter((m) => m.type === "hangup")).toEqual([
        { type: "hangup" },
      ]);
    });

    it("keeps Is this you? and its edit in the panel when the screen narrows after the call", async () => {
      setScreenWidth(DESKTOP_WIDTH);
      callStates[CALL_ID] = [confirmableCall()];
      render(<OnboardingPage />);
      const socket = await liveCall();
      const user = userEvent.setup();

      endCall(socket, "finished");
      await user.click(
        await inProfile((panel) =>
          within(panel).getByRole("button", {
            name: "Add your customers",
          }),
        ),
      );
      await user.type(
        screen.getByRole("textbox", { name: "Your customers" }),
        "Garden",
      );

      setScreenWidth(PHONE_WIDTH);

      expect(within(profile()).getByText("Is this you?")).toBeDefined();
      expect(
        (
          screen.getByRole("textbox", {
            name: "Your customers",
          }) as HTMLInputElement
        ).value,
      ).toBe("Garden");
      expect(meter()).toBeNull();
    });

    it("keeps the card when the screen widens after the call", async () => {
      setScreenWidth(PHONE_WIDTH);
      callStates[CALL_ID] = [confirmableCall()];
      render(<OnboardingPage />);
      const socket = await liveCall();
      endCall(socket, "finished");
      expect(
        await inProfile((panel) => within(panel).getByText("Is this you?")),
      ).toBeDefined();

      setScreenWidth(DESKTOP_WIDTH);

      expect(within(profile()).getByText("Is this you?")).toBeDefined();
      expect(
        within(profile()).getByRole("button", { name: "Add your customers" }),
      ).toBeDefined();
      expect(
        screen.getAllByRole("region", { name: "Your profile" }),
      ).toHaveLength(1);
    });
  });
});

describe("onboarding interview by voice: the microphone check after a call that heard nothing", () => {
  const UNHEARD_KEY = "autogpt:onboarding-voice-unheard";
  const SAY_HI = "Say hi so we know we can hear you.";
  const COULDNT_HEAR = "We couldn't hear you";
  const MIC_HELP =
    "Check that your microphone isn't muted and that your browser is using the right one. Then try again, or type instead.";
  const INVITATION = /Talk it through with Otto/;

  function unheardHeading() {
    return screen.findByRole("heading", { name: COULDNT_HEAR });
  }

  // A call that ends with nothing heard from the person.
  async function callHeardNothing() {
    callStates[CALL_ID] = [
      callRecord({
        status: "failed",
        end_reason: "user_hangup",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "no_usable_speech",
        },
      }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();
    endCall(socket, "user_hangup");
    await screen.findByText(DIDNT_HEAR_YOU);
    return socket;
  }

  // The microphone the page asked for *nth* (from 0).
  async function microphone(nth: number) {
    const stream = (await fakes.getUserMedia.mock.results[nth]
      ?.value) as MediaStream;
    return stream.getTracks()[0] as unknown as { stop: () => void };
  }

  async function clickButton(name: string) {
    await userEvent.setup().click(screen.getByRole("button", { name }));
  }

  it("remembers in the browser that the last call heard nothing", async () => {
    await callHeardNothing();

    expect(localStorage.getItem(UNHEARD_KEY)).toBe(USER_ID);
  });

  it("checks the microphone instead of calling again, then calls on its own once the person is heard", async () => {
    const first = await callHeardNothing();

    await clickButton("Call again");

    expect(await screen.findByText(SAY_HI)).toBeDefined();
    expect(
      screen.getByRole("meter", { name: "Microphone level" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Call again" })).toBeNull();
    expect(mints).toBe(1);
    expect(fakes.getUserMedia).toHaveBeenCalledTimes(2);
    // The check's click began the audio the call will play through.
    const checkContext = fakes.contexts().at(-1)!;

    fakes.personSpeaks();

    const socket = await relaySocketAfter(first);
    act(() => socket.accept());
    expect(mints).toBe(2);
    // The call takes the check's microphone, and the audio its click began.
    expect(fakes.getUserMedia).toHaveBeenCalledTimes(2);
    expect(checkContext.close).not.toHaveBeenCalled();
    expect((await microphone(1)).stop).not.toHaveBeenCalled();
    expect(screen.queryByText(SAY_HI)).toBeNull();
  });

  it("makes no request and starts no call while it listens", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    await callHeardNothing();
    await clickButton("Call again");
    await screen.findByText(SAY_HI);
    const before = requests.length;

    await passTime(5_000);

    expect(requests.slice(before)).toEqual([]);
    expect(mints).toBe(1);
    expect(fakes.sockets).toHaveLength(1);
  });

  it("says it still can't hear the person after 10 seconds, lets the microphone go, and tries again as often as asked", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    await callHeardNothing();
    await clickButton("Call again");
    await screen.findByText(SAY_HI);

    await passTime(10_000);

    const heading = await unheardHeading();
    const status = heading.closest('[role="status"]') as HTMLElement;
    expect(within(status).getByText(MIC_HELP)).toBeDefined();
    expect(screen.queryByText("We still can't hear you.")).toBeNull();
    expect((await microphone(1)).stop).toHaveBeenCalled();
    expect(fakes.contexts().at(-1)!.close).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();

    for (const attempt of [2, 3]) {
      await clickButton("Try again");
      expect(await screen.findByText(SAY_HI)).toBeDefined();
      expect(fakes.getUserMedia).toHaveBeenCalledTimes(attempt + 1);
      await passTime(10_000);
      expect(await unheardHeading()).toBeDefined();
    }

    await clickButton("Try again");
    await screen.findByText(SAY_HI);
    fakes.personSpeaks();

    await waitFor(() => expect(mints).toBe(2));
  });

  it("does not take a single click for the person", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    await callHeardNothing();
    await clickButton("Call again");
    await screen.findByText(SAY_HI);

    fakes.personSpeaks(0.9);
    await passTime(50);
    fakes.personFallsSilent();
    await passTime(1_000);

    expect(screen.getByText(SAY_HI)).toBeDefined();
    expect(mints).toBe(1);
  });

  it("opens the typed interview on Type instead, with no microphone left open", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    await callHeardNothing();
    await clickButton("Call again");
    await screen.findByText(SAY_HI);
    await passTime(10_000);
    await unheardHeading();

    await clickButton("Type instead");

    expect(
      await screen.findByRole("region", { name: "Interview with Otto" }),
    ).toBeDefined();
    expect((await microphone(1)).stop).toHaveBeenCalled();
    expect(fakes.getUserMedia).toHaveBeenCalledTimes(2);
    expect(mints).toBe(1);
  });

  it("lets the microphone go and shows the ending again on Cancel", async () => {
    await callHeardNothing();
    await clickButton("Call again");
    await screen.findByText(SAY_HI);
    await waitFor(() => expect(fakes.getUserMedia).toHaveBeenCalledTimes(2));

    await clickButton("Cancel");

    expect(screen.getByRole("button", { name: "Call again" })).toBeDefined();
    expect(screen.queryByText(SAY_HI)).toBeNull();
    expect((await microphone(1)).stop).toHaveBeenCalled();
  });

  it("leaves the check, starting no call, when the browser refuses the microphone", async () => {
    await callHeardNothing();
    fakes.refuseMicrophone("NotAllowedError");

    await clickButton("Call again");

    await waitFor(() => expect(screen.queryByText(SAY_HI)).toBeNull());
    expect(tracked("voice_interview_mic_denied")).toHaveLength(1);
    expect(mints).toBe(1);
    expect(fakes.contexts().at(-1)!.close).toHaveBeenCalled();
  });

  it("lets the microphone go when the step goes mid-check", async () => {
    await callHeardNothing();
    await clickButton("Call again");
    await screen.findByText(SAY_HI);
    await waitFor(() => expect(fakes.getUserMedia).toHaveBeenCalledTimes(2));

    cleanup();

    expect((await microphone(1)).stop).toHaveBeenCalled();
  });

  it("checks the microphone before Talk to Otto after a reload, and forgets once a call hears the person", async () => {
    localStorage.setItem(UNHEARD_KEY, USER_ID);
    render(<OnboardingPage />);

    await talkToOtto();

    expect(await screen.findByText(SAY_HI)).toBeDefined();
    expect(mints).toBe(0);
    fakes.personSpeaks();
    const socket = await relaySocketAfter();
    act(() => socket.accept());
    ready(socket);
    await screen.findByText("You're on the call with Otto");
    expect(localStorage.getItem(UNHEARD_KEY)).toBe(USER_ID);

    act(() => socket.relay({ type: "user_text", text: "Hello?" }));

    expect(localStorage.getItem(UNHEARD_KEY)).toBeNull();
  });

  it("drops the choice's invitation while the check shows on the choice, and brings it back on Cancel", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    localStorage.setItem(UNHEARD_KEY, USER_ID);
    render(<OnboardingPage />);
    await screen.findByRole("button", { name: "Talk to Otto" });
    expect(screen.getByText(INVITATION)).toBeDefined();

    await talkToOtto();

    expect(await screen.findByText(SAY_HI)).toBeDefined();
    expect(screen.queryByText(INVITATION)).toBeNull();

    await passTime(10_000);

    expect(await unheardHeading()).toBeDefined();
    expect(screen.getByText(MIC_HELP)).toBeDefined();
    expect(screen.queryByText(INVITATION)).toBeNull();

    await clickButton("Try again");
    await screen.findByText(SAY_HI);
    await clickButton("Cancel");

    expect(
      await screen.findByRole("button", { name: "Talk to Otto" }),
    ).toBeDefined();
    expect(screen.getByText(INVITATION)).toBeDefined();
  });

  it("drops the ending's message while the check shows on the ending, and brings it back on Cancel", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    await callHeardNothing();

    await clickButton("Call again");

    expect(await screen.findByText(SAY_HI)).toBeDefined();
    expect(screen.queryByText(DIDNT_HEAR_YOU)).toBeNull();

    await passTime(10_000);

    expect(await unheardHeading()).toBeDefined();
    expect(screen.getByText(MIC_HELP)).toBeDefined();
    expect(screen.queryByText(DIDNT_HEAR_YOU)).toBeNull();

    await clickButton("Try again");
    await screen.findByText(SAY_HI);
    await clickButton("Cancel");

    expect(await screen.findByText(DIDNT_HEAR_YOU)).toBeDefined();
    expect(screen.getByRole("button", { name: "Call again" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Type instead" })).toBeDefined();
  });

  it("calls at once from Talk to Otto when the browser's storage is unavailable", async () => {
    localStorage.setItem(UNHEARD_KEY, USER_ID);
    const getItem = window.localStorage.getItem.bind(window.localStorage);
    const read = vi
      .spyOn(window.localStorage, "getItem")
      .mockImplementation((key: string) => {
        if (key === UNHEARD_KEY) throw new Error("Storage is off");
        return getItem(key);
      });
    try {
      render(<OnboardingPage />);

      await talkToOtto();
      await relaySocketAfter();

      expect(screen.queryByText(SAY_HI)).toBeNull();
      expect(mints).toBe(1);
    } finally {
      read.mockRestore();
    }
  });

  it("starts a first call without any check", async () => {
    render(<OnboardingPage />);

    await talkToOtto();
    await relaySocketAfter();

    expect(screen.queryByText(SAY_HI)).toBeNull();
    expect(mints).toBe(1);
  });

  it("calls again at once after any other ending", async () => {
    callStates[CALL_ID] = [callRecord({ end_reason: "client_gone" })];
    render(<OnboardingPage />);
    const first = await liveCall();
    endCall(first, "client_gone");

    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Call again" }));
    await relaySocketAfter(first);

    expect(screen.queryByText(SAY_HI)).toBeNull();
    expect(mints).toBe(2);
  });
});

describe("onboarding interview by voice: the call fits the window", () => {
  // The step's column, which the page's padding and the window size.
  function stepColumn() {
    return screen.getByText("Tell Otto about your work").parentElement!
      .parentElement!;
  }

  function captions() {
    return screen.getByRole("log", { name: "Call captions" });
  }

  function controls() {
    return screen.getByTestId("call-controls");
  }

  async function longCall() {
    const socket = await liveCall();
    for (let turn = 0; turn < 30; turn += 1) {
      act(() => {
        socket.relay({ type: "agent_text", text: `Question ${turn}?` });
        socket.relay({ type: "turn_complete", turn, turns_left: 15 });
        socket.relay({ type: "user_text", text: `Answer ${turn}.` });
        socket.relay({ type: "turn_complete", turn, turns_left: 15 });
      });
    }
    await screen.findByText("Answer 29.");
    return socket;
  }

  it.each([
    ["on a phone", PHONE_WIDTH],
    ["on a wide screen", DESKTOP_WIDTH],
  ])(
    "keeps Hang up and Type instead below captions that scroll in the height left, %s",
    async (_screen, width) => {
      setScreenWidth(width);
      render(<OnboardingPage />);
      await longCall();

      expect(stepColumn().className).toContain("h-[calc(100svh-6rem)]");
      expect(captions().className).toContain("overflow-y-auto");
      expect(captions().className).toContain("min-h-0");
      expect(captions().className).not.toContain("max-h-64");
      const hangUp = within(controls()).getByRole("button", {
        name: "Hang up",
      });
      expect(
        within(controls()).getByRole("button", { name: "Type instead" }),
      ).toBeDefined();
      expect(precedes(captions(), hangUp)).toBe(true);
      expect(controls().className).toContain("shrink-0");
    },
  );

  it("gives a phone's call the height by hiding the step's heading, kept for screen readers", async () => {
    setScreenWidth(PHONE_WIDTH);
    render(<OnboardingPage />);
    const heading = await screen.findByText("Tell Otto about your work");
    expect(heading.parentElement!.className).not.toContain("sr-only");

    await liveCall();

    expect(heading.parentElement!.className).toContain("max-lg:sr-only");
  });

  it("puts the meter just above the call's buttons on a phone", async () => {
    setScreenWidth(PHONE_WIDTH);
    render(<OnboardingPage />);
    await longCall();

    const meter = within(controls()).getByRole("group", {
      name: /topics covered$/,
    });
    expect(
      precedes(
        meter,
        within(controls()).getByRole("button", { name: "Hang up" }),
      ),
    ).toBe(true);
  });

  it("lets the page take its natural height again once the call ends", async () => {
    callStates[CALL_ID] = [callRecord({ status: "transcribing" })];
    setScreenWidth(PHONE_WIDTH);
    render(<OnboardingPage />);
    const socket = await longCall();

    endCall(socket, "user_hangup");

    await screen.findByText(FINISHING_LINE);
    expect(stepColumn().className).not.toContain("h-[calc(100svh-6rem)]");
    expect(captions().className).toContain("max-h-64");
    expect(screen.queryByRole("button", { name: "Hang up" })).toBeNull();
  });
});

describe("onboarding interview by voice: back to a profile already confirmed", () => {
  const DETAILS: InterviewDetails = {
    business: "Fernbrook Gardens",
    role: "owner",
    team: "a crew of six",
    time_sinks: ["quotes"],
    tools: ["QuickBooks"],
    topics: ["work", "team"],
  };
  const CONFIRMED = {
    work: "Fernbrook Gardens, owner",
    customers: "",
    team: "just me",
    time: "quotes",
    tools: "QuickBooks",
  };

  // The person comes back to a call that took their interview, whose rows
  // they confirmed with a change.
  function returnsConfirmed(correctionsLeft: number) {
    latestCall = callRecord({
      interview: "taken",
      ending: "02-profile-card",
      details: DETAILS,
      confirmed_profile: CONFIRMED,
      corrections_left: correctionsLeft,
    });
    callStates[CALL_ID] = [latestCall];
  }

  function profile() {
    return screen.getByRole("region", { name: "Your profile" });
  }

  it("shows the confirmed rows as Is this you? beside the call while corrections are left", async () => {
    setScreenWidth(DESKTOP_WIDTH);
    returnsConfirmed(2);
    render(<OnboardingPage />);

    await waitFor(() =>
      expect(within(profile()).getByText("Is this you?")).toBeDefined(),
    );
    expect(within(profile()).getByText("just me")).toBeDefined();
    expect(within(profile()).queryByText("a crew of six")).toBeNull();
    expect(
      within(profile()).getByRole("button", { name: "Edit who you work with" }),
    ).toBeDefined();
  });

  it("leads on from That's me at once when nothing changed, saying only that the profile was confirmed", async () => {
    setScreenWidth(DESKTOP_WIDTH);
    returnsConfirmed(2);
    render(<OnboardingPage />);

    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "That's me" }));

    await expectPlanStep();
    await waitFor(() => expect(finishes).toEqual([CALL_ID]));
    expect(finishBodies).toEqual(['{"confirmed":true}']);
  });

  it("shows the confirmed rows on the card on a phone, and sends a further edit from what Otto heard", async () => {
    setScreenWidth(PHONE_WIDTH);
    returnsConfirmed(1);
    const user = userEvent.setup();
    render(<OnboardingPage />);

    await screen.findByText("Is this you?");
    expect(screen.getByText("just me")).toBeDefined();
    await user.click(screen.getByRole("button", { name: "Edit your tools" }));
    const tools = screen.getByRole("textbox", { name: "Your tools" });
    await user.clear(tools);
    await user.type(tools, "QuickBooks, Square");
    await user.click(screen.getByRole("button", { name: "That's me" }));

    await expectPlanStep();
    expect(finishes).toEqual([CALL_ID]);
    expect(JSON.parse(finishBodies[0])).toEqual({
      confirmed: true,
      corrections:
        "Not right: Who you work with: a crew of six\nAlso: Who you work with: just me\nNot right: Your tools: QuickBooks\nAlso: Your tools: QuickBooks, Square",
      profile: { ...CONFIRMED, tools: "QuickBooks, Square" },
    });
  });

  it("keeps the edits when a second correction fails, and offers the way on without them", async () => {
    setScreenWidth(PHONE_WIDTH);
    returnsConfirmed(1);
    server.use(
      http.post(`${VOICE}/:callId/finish`, ({ params }) => {
        finishes.push(String(params.callId));
        return HttpResponse.json({ detail: "down" }, { status: 500 });
      }),
    );
    const user = userEvent.setup();
    render(<OnboardingPage />);

    await user.click(
      await screen.findByRole("button", { name: "Edit your tools" }),
    );
    const tools = screen.getByRole("textbox", { name: "Your tools" });
    await user.clear(tools);
    await user.type(tools, "Square{Enter}");
    await user.click(screen.getByRole("button", { name: "That's me" }));

    expect(await screen.findByRole("alert")).toBeDefined();
    expect(screen.getByText("Square")).toBeDefined();
    await user.click(
      screen.getByRole("button", { name: "Continue without my changes" }),
    );

    await expectPlanStep();
    expect(finishes).toEqual([CALL_ID]);
  });

  it.each([
    ["beside the call", DESKTOP_WIDTH],
    ["on a phone", PHONE_WIDTH],
  ])(
    "shows the confirmed rows read-only %s once no corrections are left",
    async (_where, width) => {
      setScreenWidth(width);
      returnsConfirmed(0);
      render(<OnboardingPage />);

      const settled = await screen.findByRole("region", {
        name: "Here's what Otto has",
      });
      expect(within(settled).getByText("just me")).toBeDefined();
      expect(within(settled).queryByText("a crew of six")).toBeNull();
      expect(screen.queryByRole("button", { name: /^Edit / })).toBeNull();
      expect(screen.queryByRole("button", { name: "That's me" })).toBeNull();
    },
  );
});

describe("onboarding interview by voice: showing the person is heard", () => {
  const ON_CALL = "You're on the call with Otto";

  function listening() {
    return screen.queryByTestId("call-listening");
  }

  // A fresh call gone live, past Otto's first turn: he spoke, then fell
  // quiet past the pause he takes between phrases.
  async function pastOttosFirstTurn() {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    render(<OnboardingPage />);
    const { socket, room } = await liveRoomCall();
    act(() => {
      room.ottoJoins();
      fakes.ottoSounds();
    });
    await passTime(100);
    act(() => fakes.ottoFallsSilent());
    await passTime(600);
    return { socket, room };
  }

  it("shows Listening once the person has spoken for about 200 ms after Otto's first turn", async () => {
    await pastOttosFirstTurn();
    expect(listening()).toBeNull();

    fakes.personSpeaks();
    await passTime(250);

    const line = listening();
    expect(line?.textContent).toBe("Listening…");
    expect(line?.getAttribute("aria-hidden")).toBe("true");
  });

  it("does not show Listening for a single knock", async () => {
    await pastOttosFirstTurn();

    fakes.personSpeaks(0.9);
    await passTime(50);
    fakes.personFallsSilent();
    await passTime(500);

    expect(listening()).toBeNull();
  });

  it("goes back to the usual line about a second after the person goes quiet", async () => {
    await pastOttosFirstTurn();
    fakes.personSpeaks();
    await passTime(250);
    expect(listening()).not.toBeNull();

    fakes.personFallsSilent();
    await passTime(700);
    expect(listening()).not.toBeNull();
    await passTime(400);

    expect(listening()).toBeNull();
    expect(screen.getByTestId("call-status").className).not.toContain(
      "opacity-0",
    );
  });

  it("never shows Listening while Otto's voice carries sound, nor in the 500 ms after", async () => {
    await pastOttosFirstTurn();
    fakes.personSpeaks();
    await passTime(250);
    expect(listening()).not.toBeNull();

    act(() => fakes.ottoSounds());
    await passTime(100);
    expect(listening()).toBeNull();
    await passTime(1_000);
    expect(listening()).toBeNull();

    act(() => fakes.ottoFallsSilent());
    await passTime(450);
    expect(listening()).toBeNull();
    await passTime(400);

    expect(listening()).not.toBeNull();
  });

  it("never shows Listening before Otto is first heard on a fresh call", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    render(<OnboardingPage />);
    const { room } = await liveRoomCall();
    act(() => {
      room.ottoJoins();
    });

    fakes.personSpeaks();
    await passTime(2_000);

    expect(listening()).toBeNull();
    expect(screen.getByText(ON_CALL)).toBeDefined();
  });

  it("shows Listening at once on a call rejoined after a drop, before Otto speaks again", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    keepTicket();
    latestCall = liveRoomRecord();
    callStates[CALL_ID] = [latestCall];
    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Rejoin" }));
    const socket = await relaySocketAfter();
    act(() => socket.accept());
    act(() => socket.relay({ type: "resumed", gap_s: 4.1 }));
    expect(await screen.findByText("Reconnected")).toBeDefined();

    fakes.personSpeaks();
    await passTime(250);

    expect(listening()).not.toBeNull();
  });

  it("clears Listening the moment the person presses Hang up", async () => {
    await pastOttosFirstTurn();
    fakes.personSpeaks();
    await passTime(250);
    expect(listening()).not.toBeNull();

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Hang up" }));

    expect(listening()).toBeNull();
    expect(screen.getByText("Hanging up…")).toBeDefined();
    await passTime(500);
    expect(listening()).toBeNull();
  });

  it("keeps the status screen readers hear unchanged as Listening comes and goes", async () => {
    await pastOttosFirstTurn();
    const status = screen.getByText(ON_CALL);
    expect(status.getAttribute("role")).toBe("status");
    const changes: MutationRecord[] = [];
    const observer = new MutationObserver((records) =>
      changes.push(...records),
    );
    observer.observe(status, {
      childList: true,
      subtree: true,
      characterData: true,
    });

    fakes.personSpeaks();
    await passTime(250);
    const line = listening();
    expect(line).not.toBeNull();
    // Listening is drawn over the status, in the same cell, so the line
    // keeps its height; it is hidden from screen readers and sits outside
    // the status region.
    expect(line?.getAttribute("aria-hidden")).toBe("true");
    expect(line?.closest("[role=status]")).toBeNull();
    const shown = screen.getByTestId("call-status");
    expect(shown.contains(status)).toBe(true);
    expect(line?.parentElement).toBe(shown.parentElement);
    expect(shown.className).toContain("opacity-0");
    expect(shown.className).toContain("col-start-1 row-start-1");
    expect(line?.className).toContain("col-start-1 row-start-1");
    fakes.personFallsSilent();
    await passTime(1_200);
    expect(listening()).toBeNull();
    observer.disconnect();

    expect(changes).toEqual([]);
    expect(screen.getByText(ON_CALL)).toBe(status);
    expect(screen.getByTestId("call-status").className).not.toContain(
      "opacity-0",
    );
    expect(
      screen
        .getAllByRole("status")
        .some((region) => region.textContent?.includes("Listening")),
    ).toBe(false);
  });
});

describe("onboarding interview by voice: Back from the typed interview", () => {
  const TYPING_KEY = `autogpt:onboarding-interview-typing:${USER_ID}`;
  const TYPED_ANSWER = "I run a bakery with five staff.";

  async function clickButton(name: string) {
    await userEvent.setup().click(await screen.findByRole("button", { name }));
  }

  async function typeInsteadFromChoice() {
    render(<OnboardingPage />);
    await clickButton("Type instead");
    await screen.findByText(GREETING);
  }

  function expectTheChoice() {
    return waitFor(() => {
      expect(
        screen.getByRole("button", { name: "Talk to Otto" }),
      ).toBeDefined();
      expect(
        screen.getByRole("button", { name: "Type instead" }),
      ).toBeDefined();
    });
  }

  function expectStillOnTheInterview() {
    const state = useOnboardingWizardStore.getState();
    expect(state.currentStep).toBe(state.steps.interview);
    expect(screen.queryByTestId("step-role")).toBeNull();
  }

  function expectRoleStep() {
    return waitFor(() => expect(screen.getByTestId("step-role")).toBeDefined());
  }

  it("shows the choice again, staying on the interview step", async () => {
    await typeInsteadFromChoice();

    await clickButton("Back");

    await expectTheChoice();
    expect(screen.queryByText(GREETING)).toBeNull();
    expectStillOnTheInterview();
  });

  it("goes to the previous step from the choice itself", async () => {
    render(<OnboardingPage />);
    await screen.findByRole("button", { name: "Talk to Otto" });

    await clickButton("Back");

    await expectRoleStep();
  });

  it("goes to the previous step on a second Back, from the choice it showed", async () => {
    await typeInsteadFromChoice();
    await clickButton("Back");
    await expectTheChoice();

    await clickButton("Back");

    await expectRoleStep();
  });

  it("opens the same interview, with its messages, on Type instead again", async () => {
    typedMessages = [KICKOFF_ROW, GREETING_ROW, TYPED_ANSWER_ROW];
    await typeInsteadFromChoice();
    expect(screen.getByText(TYPED_ANSWER)).toBeDefined();
    await clickButton("Back");
    await expectTheChoice();

    await clickButton("Type instead");

    expect(await screen.findByText(TYPED_ANSWER)).toBeDefined();
    expect(screen.getByText(GREETING)).toBeDefined();
    expect(mints).toBe(0);
  });

  it("clears a start failure, and opens the interview on Type instead again", async () => {
    refuseTypedStartOnce({ status: 500, body: { detail: "boom" } });
    render(<OnboardingPage />);
    await clickButton("Type instead");
    await screen.findByRole("button", { name: "Try again" });

    await clickButton("Back");
    await expectTheChoice();
    await clickButton("Type instead");

    expect(await screen.findByText(GREETING)).toBeDefined();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  });

  it("forgets the choice to type, so a reload opens the choice", async () => {
    await typeInsteadFromChoice();
    expect(sessionStorage.getItem(TYPING_KEY)).toBe("1");

    await clickButton("Back");
    await expectTheChoice();

    expect(sessionStorage.getItem(TYPING_KEY)).toBeNull();
    cleanup();
    useOnboardingWizardStore.getState().reset();
    resetCopilotChatRegistry();
    useCopilotStreamStore.getState().resetAll();
    render(<OnboardingPage />);

    await expectTheChoice();
    expect(screen.queryByText(GREETING)).toBeNull();
  });

  it("goes to the previous step while the voice flag is off", async () => {
    flags = { [FrontendFlag.ONBOARDING_INTERVIEW]: true };
    render(<OnboardingPage />);
    await screen.findByText(GREETING);

    await clickButton("Back");

    await expectRoleStep();
    expect(useOnboardingWizardStore.getState().stepBack).toBeNull();
  });

  it("goes to the previous step when the browser has denied the microphone", async () => {
    fakes.denyMicrophonePermission();
    render(<OnboardingPage />);
    await screen.findByText(GREETING);

    await clickButton("Back");

    await expectRoleStep();
  });

  it("goes to the previous step when the microphone was refused on the call", async () => {
    fakes.refuseMicrophone("NotAllowedError");
    render(<OnboardingPage />);
    await clickButton("Talk to Otto");
    await screen.findByText(GREETING);

    await clickButton("Back");

    await expectRoleStep();
  });

  it("goes to the previous step when the server cannot offer a call", async () => {
    server.use(
      http.get("/api/proxy/api/onboarding/brain-dump/interview", () =>
        HttpResponse.json({ ...NO_INTERVIEW, voice_available: false }),
      ),
    );
    render(<OnboardingPage />);
    await screen.findByText(GREETING);

    await clickButton("Back");

    await expectRoleStep();
  });

  it("goes to the previous step once the typed interview is over", async () => {
    server.use(
      http.get("/api/proxy/api/onboarding/brain-dump/interview", () =>
        HttpResponse.json({
          ...NO_INTERVIEW,
          session_id: SESSION_ID,
          stage: "handed_off",
          is_over: true,
        }),
      ),
      getStartOnboardingInterviewMockHandler200(() => ({
        session_id: SESSION_ID,
        turn_id: null,
        stage: "handed_off",
      })),
    );
    typedMessages = [KICKOFF_ROW, GREETING_ROW, TYPED_ANSWER_ROW];
    render(<OnboardingPage />);
    await screen.findByText(TYPED_ANSWER);

    await clickButton("Back");

    await expectRoleStep();
  });
});

describe("onboarding interview by voice: what the step reports", () => {
  const UNHEARD_KEY = "autogpt:onboarding-voice-unheard";
  const SAY_HI = "Say hi so we know we can hear you.";

  async function clickButton(name: string) {
    await userEvent.setup().click(await screen.findByRole("button", { name }));
  }

  // The call's ending after a hang-up that kept the person's words.
  async function hungUpCall() {
    callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
    render(<OnboardingPage />);
    const socket = await liveCall();
    endCall(socket, "user_hangup");
    await screen.findByRole("button", { name: "Call again" });
    return socket;
  }

  // A call that ends with nothing heard from the person.
  async function callHeardNothing() {
    callStates[CALL_ID] = [
      callRecord({
        status: "failed",
        end_reason: "user_hangup",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "no_usable_speech",
        },
      }),
    ];
    render(<OnboardingPage />);
    const socket = await liveCall();
    endCall(socket, "user_hangup");
    await screen.findByText(DIDNT_HEAR_YOU);
    return socket;
  }

  describe("how the person chose to do it", () => {
    it("reports Talk to Otto on the choice as voice, at the press", async () => {
      fakes.refuseMicrophone("NotAllowedError");
      render(<OnboardingPage />);

      await clickButton("Talk to Otto");
      await screen.findByText(GREETING);

      expect(tracked("interview_mode_chosen")).toEqual([{ mode: "voice" }]);
    });

    it("reports Talk to Otto before the microphone check it opens", async () => {
      localStorage.setItem(UNHEARD_KEY, USER_ID);
      render(<OnboardingPage />);

      await clickButton("Talk to Otto");

      expect(await screen.findByText(SAY_HI)).toBeDefined();
      expect(tracked("interview_mode_chosen")).toEqual([{ mode: "voice" }]);
      expect(mints).toBe(0);
    });

    it("reports Type instead on the choice as text", async () => {
      render(<OnboardingPage />);

      await clickButton("Type instead");
      await screen.findByText(GREETING);

      expect(tracked("interview_mode_chosen")).toEqual([{ mode: "text" }]);
    });

    it("reports Type instead on the microphone check as text", async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      await callHeardNothing();
      await clickButton("Call again");
      await screen.findByText(SAY_HI);
      await passTime(10_000);
      await screen.findByRole("heading", { name: "We couldn't hear you" });

      await clickButton("Type instead");
      await screen.findByRole("region", { name: "Interview with Otto" });

      // The first call's Talk to Otto, then the check's Type instead.
      expect(tracked("interview_mode_chosen")).toEqual([
        { mode: "voice" },
        { mode: "text" },
      ]);
    });

    it("reports nothing when typing opens because the browser denied the microphone", async () => {
      fakes.denyMicrophonePermission();
      render(<OnboardingPage />);

      await screen.findByText(GREETING);

      expect(tracked("interview_mode_chosen")).toEqual([]);
    });

    it("reports nothing when typing opens because the server cannot offer a call", async () => {
      server.use(
        http.get("/api/proxy/api/onboarding/brain-dump/interview", () =>
          HttpResponse.json({ ...NO_INTERVIEW, voice_available: false }),
        ),
      );
      render(<OnboardingPage />);

      await screen.findByText(GREETING);

      expect(tracked("interview_mode_chosen")).toEqual([]);
    });

    it("reports nothing when typing opens from a choice remembered in the tab", async () => {
      sessionStorage.setItem(
        `autogpt:onboarding-interview-typing:${USER_ID}`,
        "1",
      );
      render(<OnboardingPage />);

      await screen.findByText(GREETING);

      expect(tracked("interview_mode_chosen")).toEqual([]);
    });

    it("reports nothing more for Type instead on a call's ending", async () => {
      await hungUpCall();
      vi.mocked(capturePostHogEvent).mockClear();

      await clickButton("Type instead");
      await screen.findByRole("region", { name: "Interview with Otto" });

      expect(tracked("interview_mode_chosen")).toEqual([]);
    });
  });

  describe("the microphone check", () => {
    it("reports the person was heard", async () => {
      await callHeardNothing();
      await clickButton("Call again");
      await screen.findByText(SAY_HI);

      fakes.personSpeaks();

      await waitFor(() => expect(mints).toBe(2));
      expect(tracked("voice_interview_mic_check")).toEqual([
        { outcome: "heard" },
      ]);
    });

    it("reports nothing was heard in the check's window", async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      await callHeardNothing();
      await clickButton("Call again");
      await screen.findByText(SAY_HI);

      await passTime(10_000);
      await screen.findByRole("heading", { name: "We couldn't hear you" });
      // Leaving a check that already ended says nothing more.
      await clickButton("Type instead");
      await screen.findByRole("region", { name: "Interview with Otto" });

      expect(tracked("voice_interview_mic_check")).toEqual([
        { outcome: "unheard" },
      ]);
    });

    it("reports a check left on Cancel", async () => {
      await callHeardNothing();
      await clickButton("Call again");
      await screen.findByText(SAY_HI);
      await waitFor(() => expect(fakes.getUserMedia).toHaveBeenCalledTimes(2));

      await clickButton("Cancel");

      expect(tracked("voice_interview_mic_check")).toEqual([
        { outcome: "cancelled" },
      ]);
    });

    it("reports a check the browser refused the microphone for", async () => {
      await callHeardNothing();
      fakes.refuseMicrophone("NotFoundError");

      await clickButton("Call again");

      await waitFor(() =>
        expect(tracked("voice_interview_mic_check")).toEqual([
          { outcome: "refused" },
        ]),
      );
      expect(tracked("voice_interview_mic_failed")).toEqual([
        { error_name: "NotFoundError" },
      ]);
    });
  });

  describe("a microphone that did not open", () => {
    it("reports a denial by its name, beside the denial", async () => {
      fakes.refuseMicrophone("NotAllowedError");
      render(<OnboardingPage />);

      await clickButton("Talk to Otto");
      await screen.findByText(GREETING);

      expect(tracked("voice_interview_mic_failed")).toEqual([
        { error_name: "NotAllowedError" },
      ]);
      expect(tracked("voice_interview_mic_denied")).toEqual([{}]);
    });

    it("reports a microphone in use elsewhere, which is no denial", async () => {
      fakes.refuseMicrophone("NotReadableError");
      render(<OnboardingPage />);

      await clickButton("Talk to Otto");
      await screen.findByText(GREETING);

      expect(tracked("voice_interview_mic_failed")).toEqual([
        { error_name: "NotReadableError" },
      ]);
      expect(tracked("voice_interview_mic_denied")).toEqual([]);
    });
  });

  describe("a call the server refuses to start", () => {
    it.each([
      [
        "a limit",
        {
          status: 429,
          body: { detail: { message: "Used.", retry_after_seconds: 60 } },
        },
        "busy",
      ],
      ["a spent budget", { status: 429, body: VOICE_BUDGET_SPENT }, "spent"],
      ["unavailable", { status: 503, body: { detail: "Down" } }, "unavailable"],
      ["any other refusal", { status: 500, body: { detail: "Err" } }, "failed"],
    ])("reports %s by its kind", async (_name, answer: Answer, why: string) => {
      refuseCallStartOnce(answer);
      render(<OnboardingPage />);

      await clickButton("Talk to Otto");

      await waitFor(() =>
        expect(tracked("voice_interview_start_failed")).toEqual([
          { stage: "server", why },
        ]),
      );
    });

    it("reports voice off for the person as the server's refusal", async () => {
      refuseCallStartOnce({
        status: 404,
        body: { detail: "Feature not available" },
      });
      render(<OnboardingPage />);

      await clickButton("Talk to Otto");
      await screen.findByText(GREETING);

      expect(tracked("voice_interview_start_failed")).toEqual([
        { stage: "server", why: "off" },
      ]);
    });

    it("reports nothing for a start refused because a call holds the interview", async () => {
      refuseCallStartOnce({
        status: 409,
        body: { detail: { code: "call_in_progress", call_id: OTHER_CALL_ID } },
      });
      render(<OnboardingPage />);

      await clickButton("Talk to Otto");
      await screen.findByRole("button", { name: "End that call" });

      expect(tracked("voice_interview_start_failed")).toEqual([]);
    });
  });

  describe("a call's socket that closes before the call goes live", () => {
    it("reports the close code once the relay refuses the start outright", async () => {
      render(<OnboardingPage />);

      await refusedStart(1008, { error: "token_invalid" });
      await screen.findByText(
        "We couldn't start the call. Try again, or type instead.",
      );

      expect(tracked("voice_interview_start_failed")).toEqual([
        { stage: "socket", why: "1008" },
      ]);
    });

    it("reports once, after the retries the relay asks for", async () => {
      render(<OnboardingPage />);
      let socket = await refusedStart(1013);
      for (let retry = 0; retry < 3; retry += 1) {
        expect(tracked("voice_interview_start_failed")).toEqual([]);
        socket = await relaySocketAfter(socket);
        act(() => socket.accept());
        act(() => socket.drop(1013));
      }

      await screen.findByText(/Otto can't take calls right now/);
      expect(tracked("voice_interview_start_failed")).toEqual([
        { stage: "socket", why: "1013" },
      ]);
    });

    it("says closed for a close that names no code", async () => {
      render(<OnboardingPage />);

      await refusedStart(0);
      await screen.findByText(
        "We couldn't start the call. Try again, or type instead.",
      );

      expect(tracked("voice_interview_start_failed")).toEqual([
        { stage: "socket", why: "closed" },
      ]);
    });
  });

  it("reports a call's finish that gave up", async () => {
    callStates[CALL_ID] = [
      callRecord({
        status: "failed",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "quality_check_unavailable",
        },
      }),
    ];
    server.use(
      http.post(`${VOICE}/:callId/finish`, () =>
        HttpResponse.json({ detail: "Internal error" }, { status: 500 }),
      ),
    );
    render(<OnboardingPage />);
    const socket = await liveCall();
    endCall(socket, "finished");

    await clickButton("Try again");
    await screen.findByText("That didn't go through. Try again.");

    expect(tracked("interview_finish_failed")).toEqual([
      { mode: "voice", kind: "failed" },
    ]);
  });

  describe("Skip", () => {
    it("reports a skip from the choice, before anything was said", async () => {
      render(<OnboardingPage />);
      await screen.findByRole("button", { name: "Talk to Otto" });

      await clickButton("Skip for now");
      await expectPlanStep();

      expect(tracked("interview_skipped")).toEqual([
        { mode: "voice", from: "choice", answered: false },
      ]);
    });

    it("reports a skip from a call's ending beside its ending action", async () => {
      callStates[CALL_ID] = [
        callRecord({
          status: "failed",
          hand_off: {
            status: "failed",
            input_mode: "typed",
            error_code: "insufficient_content",
          },
        }),
      ];
      render(<OnboardingPage />);
      const socket = await liveCall();
      endCall(socket, "finished");

      await clickButton("Continue without it");
      await expectPlanStep();

      expect(tracked("interview_skipped")).toEqual([
        { mode: "voice", from: "ending", answered: true },
      ]);
      expect(tracked("ending_action")).toEqual([
        { mode: "voice", ending: "insufficient", action: "skip" },
      ]);
    });

    it("says the person answered once a call heard them", async () => {
      callStates[CALL_ID] = [
        callRecord({
          status: "failed",
          end_reason: "user_hangup",
          hand_off: {
            status: "failed",
            input_mode: "typed",
            error_code: "some_new_failure",
          },
        }),
      ];
      render(<OnboardingPage />);
      const socket = await liveCall();
      act(() => socket.relay({ type: "user_text", text: "I run a shop." }));
      endCall(socket, "user_hangup");
      await screen.findByText(SAVE_FAILED);

      await clickButton("Skip for now");
      await expectPlanStep();

      expect(tracked("interview_skipped")).toEqual([
        { mode: "voice", from: "ending", answered: true },
      ]);
    });
  });
});

describe("onboarding interview by voice: a silent call after one that left a take", () => {
  const UNHEARD_KEY = "autogpt:onboarding-voice-unheard";
  const SAY_HI = "Say hi so we know we can hear you.";

  async function clickButton(name: string) {
    await userEvent.setup().click(await screen.findByRole("button", { name }));
  }

  // The call's ending after a hang-up that kept the person's words.
  async function hungUpCall() {
    callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
    render(<OnboardingPage />);
    const socket = await liveCall();
    endCall(socket, "user_hangup");
    await screen.findByRole("button", { name: "Call again" });
  }
  it("checks the microphone before the next call, whichever ending shows", async () => {
    await hungUpCall();
    const first = fakes.socket()!;
    mintAnswer = { ...STARTED, call_id: OTHER_CALL_ID };
    callStates[OTHER_CALL_ID] = [
      callRecord({
        call_id: OTHER_CALL_ID,
        status: "failed",
        end_reason: "user_hangup",
        hand_off: {
          status: "failed",
          input_mode: "typed",
          error_code: "no_usable_speech",
        },
      }),
    ];
    latestCall = callRecord({ end_reason: "user_hangup" });
    await clickButton("Call again");
    const second = await relaySocketAfter(first);
    act(() => second.accept());
    ready(second);
    await screen.findByText("You're on the call with Otto");
    endCall(second, "user_hangup");
    await screen.findByText(
      "We didn't hear you on that call. What you said before is still saved.",
    );
    expect(localStorage.getItem(UNHEARD_KEY)).toBe(USER_ID);

    await clickButton("Call again");

    expect(await screen.findByText(SAY_HI)).toBeDefined();
    expect(mints).toBe(2);
    // The saved words' line stays: it is what Meet your team rests on.
    expect(
      screen.getByText(
        "We didn't hear you on that call. What you said before is still saved.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
  });
});

describe("onboarding interview by voice: a spent voice budget from an ending's Call again", () => {
  async function clickButton(name: string) {
    await userEvent.setup().click(await screen.findByRole("button", { name }));
  }

  // The call's ending after a hang-up that kept the person's words.
  async function hungUpCall() {
    callStates[CALL_ID] = [callRecord({ end_reason: "user_hangup" })];
    render(<OnboardingPage />);
    const socket = await liveCall();
    endCall(socket, "user_hangup");
    await screen.findByRole("button", { name: "Call again" });
  }

  // The typed interview, over, with a call offered from its ending.
  function typedInterviewOver() {
    server.use(
      http.get("/api/proxy/api/onboarding/brain-dump/interview", () =>
        HttpResponse.json({
          ...NO_INTERVIEW,
          session_id: SESSION_ID,
          stage: "handed_off",
          is_over: true,
        }),
      ),
      getStartOnboardingInterviewMockHandler200(() => ({
        session_id: SESSION_ID,
        turn_id: null,
        stage: "handed_off",
      })),
    );
    typedMessages = [KICKOFF_ROW, GREETING_ROW, TYPED_ANSWER_ROW];
  }

  async function openStartOver() {
    await clickButton("Start over");
    return screen.getByRole("group", { name: "Start over" });
  }
  it("opens a fresh typed interview from a call that started one over, never the one set aside", async () => {
    typedInterviewOver();
    render(<OnboardingPage />);
    await screen.findByText("I run a bakery with five staff.");
    // Typed into the interview being set aside, and never sent.
    sessionStorage.setItem(
      `autogpt:chat-draft:${USER_ID}:onboarding-interview`,
      "Half an answer",
    );
    await openStartOver();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Call again" }));
    const socket = await relaySocketAfter();
    act(() => socket.accept());
    ready(socket);
    await screen.findByText("You're on the call with Otto");

    const endTheCall = holdCallEnd();
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Type instead" }));

    expect(await screen.findByText(OPENING_QUESTION)).toBeDefined();
    expect(screen.queryByText("I run a bakery with five staff.")).toBeNull();
    const box =
      screen.getByPlaceholderText<HTMLTextAreaElement>("Type your answer…");
    expect(box.value).toBe("");
    endTheCall();
  });

  it("keeps the typed ending, says so, and offers no call from then on", async () => {
    typedInterviewOver();
    refuseCallStartOnce({ status: 429, body: VOICE_BUDGET_SPENT });
    render(<OnboardingPage />);
    await screen.findByRole("button", { name: "Meet your team" });
    await openStartOver();

    await clickButton("Call again");

    const spent = await screen.findByText(VOICE_TIME_USED);
    expect(spent.getAttribute("role")).toBe("status");
    expect(
      screen.getByRole("button", { name: "Meet your team" }),
    ).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();
    const ways = await openStartOver();
    expect(within(ways).queryByRole("button", { name: "Call again" })).toBe(
      null,
    );
    expect(
      within(ways).getByRole("button", { name: "Type instead" }),
    ).toBeDefined();
    expect(mints).toBe(1);
  });

  it("keeps a call's ending and its Start over without Call again after a spent start-over", async () => {
    await hungUpCall();
    const first = fakes.socket()!;
    callStates[CALL_ID] = [callRecord()];
    mintAnswer = { ...STARTED, call_id: OTHER_CALL_ID };
    callStates[OTHER_CALL_ID] = [callRecord({ call_id: OTHER_CALL_ID })];
    await clickButton("Call again");
    const second = await relaySocketAfter(first);
    act(() => second.accept());
    ready(second);
    await screen.findByText("You're on the call with Otto");
    endCall(second, "finished");
    await screen.findByRole("button", { name: "Start over" });
    refuseCallStartOnce({ status: 429, body: VOICE_BUDGET_SPENT });

    await openStartOver();
    await clickButton("Call again");

    expect(await screen.findByText(VOICE_TIME_USED)).toBeDefined();
    const ways = await openStartOver();
    expect(within(ways).queryByRole("button", { name: "Call again" })).toBe(
      null,
    );
    expect(screen.queryByRole("button", { name: "Talk to Otto" })).toBeNull();
    expect(mints).toBe(3);
  });
});

describe("onboarding interview by voice: a call's start that says voice is off", () => {
  it("goes to the previous step on Back from the typing it opens", async () => {
    refuseCallStartOnce({
      status: 404,
      body: { detail: "Feature not available" },
    });
    render(<OnboardingPage />);
    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Talk to Otto" }));
    await screen.findByText(GREETING);

    await userEvent
      .setup()
      .click(await screen.findByRole("button", { name: "Back" }));

    await waitFor(() => expect(screen.getByTestId("step-role")).toBeDefined());
    expect(mints).toBe(1);
  });
});
