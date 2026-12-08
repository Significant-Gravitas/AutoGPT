import type { ConfirmedProfile } from "@/app/api/__generated__/models/confirmedProfile";
import type { FinalizeResponse } from "@/app/api/__generated__/models/finalizeResponse";
import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";
import type { VoiceCallRoom } from "@/app/api/__generated__/models/voiceCallRoom";
import type { VoiceCallStatusResponse } from "@/app/api/__generated__/models/voiceCallStatusResponse";
import type { VoiceCallStatusResponseStatus } from "@/app/api/__generated__/models/voiceCallStatusResponseStatus";
import {
  type CallRoomPass,
  isCallRoomPass,
  isVoiceCallCaps,
} from "@/services/onboarding/voice-call-ticket";
import { describeWait, type Refusal } from "../../helpers";
import { confirmedRowsOf } from "../Endings/helpers";
import type { RelayMessage } from "./protocol";

// The browser's language, which a call starts in when it offers it. The
// server reads only the tag's language and ignores one it cannot.
const MAX_LANGUAGE_TAG_CHARS = 35;

export function browserLanguage() {
  if (typeof navigator === "undefined") return undefined;
  const tag = navigator.language;
  return tag && tag.length <= MAX_LANGUAGE_TAG_CHARS ? tag : undefined;
}

// A start's body with the call's language on it, when there is one.
export function withLanguage<T extends object>(
  body: T | undefined,
  language: string | undefined,
) {
  return language ? { ...body, language } : body;
}

// A dropped socket may re-attach to its call for this long, as the relay
// holds the call for it, trying this often.
export const REATTACH_WINDOW_MS = 15_000;
export const REATTACH_RETRY_MS = 500;
// Once a call is over, what became of its words is read this often for this
// long; after that the person may type instead while it is still read, more
// slowly.
export const ENDING_POLL_MS = 2_000;
export const ENDING_WINDOW_MS = 30_000;
export const ENDING_SLOW_POLL_MS = 5_000;
// A call someone asked to end leaves the live state within a second or so.
export const END_POLL_MS = 1_000;
export const END_WAIT_MS = 10_000;
// A relay that refuses a start with "try again" (1013) gives the start token
// back first, or never spent it, so the same token is tried again, a few
// times. A retry the relay refuses outright (1008) is a start that failed.
export const START_RETRIES = 3;
export const START_RETRY_MS = 1_500;
// "Reconnected" stays up this long after a re-attach.
export const RESUMED_NOTICE_MS = 4_000;
// A Hang up the relay has not answered with `ended` this soon is sent again
// through the REST API's end route.
export const HANGUP_FALLBACK_MS = 5_000;
// A read the step opens on that has not answered this soon is given up, and
// the choice shows.
export const OPENING_READ_TIMEOUT_MS = 8_000;
// The browser joins the call's room while it opens the relay's socket; a
// join LiveKit has not let through this soon is a call that could not connect
// its audio. A locked-down network can take a while to find a way through.
export const ROOM_JOIN_TIMEOUT_MS = 10_000;
// Once the call ends, the browser stays in the room while Otto's last words
// play, until the relay leaves it, for at most this long.
export const ROOM_PLAYOUT_MS = 20_000;
// The microphone check before a call after one that heard nothing gives the
// person this long to be heard.
export const MIC_CHECK_WINDOW_MS = 10_000;
// How often the page reads how Otto's speech fares in the call's room.
export const OTTO_STATS_POLL_MS = 5_000;

// --- The call's room ------------------------------------------------------

// The room the start names for the call, when it names one the browser can
// join.
export function roomPassOf(room: VoiceCallRoom): CallRoomPass | null {
  const pass = { url: room.url, token: room.token };
  return isCallRoomPass(pass) ? pass : null;
}

// The room a rejoin joins again: the LiveKit project the server names for
// the live call, with the token this tab kept for it; null when either is
// missing.
export function rejoinPassOf(
  call: VoiceCallStatusResponse,
  roomToken: string | null,
): CallRoomPass | null {
  const pass = { url: call.livekit_url, token: roomToken };
  return isCallRoomPass(pass) ? pass : null;
}

export class RoomJoinTimeout extends Error {
  constructor() {
    super("The call's room did not let the browser in in time");
    this.name = "RoomJoinTimeout";
  }
}

export type RoomJoinFailure = "timeout" | "refused" | "failed";

// Why the browser could not join a call's room: it took too long, LiveKit
// refused it (a full plan, a token it would not take), or it failed.
export function roomJoinFailureOf(error: unknown): RoomJoinFailure {
  if (error instanceof RoomJoinTimeout) return "timeout";
  if (!error || typeof error !== "object") return "failed";
  const failure = error as Record<string, unknown>;
  if (failure.name !== "ConnectionError") return "failed";
  const status = typeof failure.status === "number" ? failure.status : 0;
  const isRefused =
    failure.reasonName === "NotAllowed" || (status >= 400 && status < 500);
  return isRefused ? "refused" : "failed";
}

// A message from the relay, read field by field, or null for anything the
// relay does not send: a frame of another shape never reaches the handlers.
export function parseRelayMessage(data: string): RelayMessage | null {
  let value: unknown;
  try {
    value = JSON.parse(data);
  } catch {
    return null;
  }
  if (!value || typeof value !== "object") return null;
  const message = value as Record<string, unknown>;
  switch (message.type) {
    case "ready":
      return typeof message.call_id === "string" &&
        isVoiceCallCaps(message.caps) &&
        typeof message.resume === "string"
        ? {
            type: "ready",
            call_id: message.call_id,
            caps: message.caps,
            resume: message.resume,
          }
        : null;
    case "user_text":
    case "agent_text":
      return typeof message.text === "string"
        ? { type: message.type, text: message.text }
        : null;
    case "interrupted":
      return { type: "interrupted" };
    case "turn_complete":
      return isCount(message.turn) && isCount(message.turns_left)
        ? {
            type: "turn_complete",
            turn: message.turn,
            turns_left: message.turns_left,
          }
        : null;
    case "wrap_up":
      return typeof message.reason === "string"
        ? { type: "wrap_up", reason: message.reason }
        : null;
    case "details":
      return isDetails(message.details)
        ? { type: "details", details: message.details }
        : null;
    case "duplex":
      return message.mode === "half" &&
        (message.by === "probe" || message.by === "captions")
        ? { type: "duplex", mode: "half", by: message.by }
        : null;
    case "resumed":
      return isCount(message.gap_s)
        ? { type: "resumed", gap_s: message.gap_s }
        : null;
    case "ended":
      return typeof message.reason === "string" && isCount(message.elapsed_s)
        ? {
            type: "ended",
            reason: message.reason,
            elapsed_s: message.elapsed_s,
          }
        : null;
    case "error":
      return typeof message.error === "string"
        ? {
            type: "error",
            error: message.error,
            call_id:
              typeof message.call_id === "string" ? message.call_id : null,
          }
        : null;
    case "pong":
      return {
        type: "pong",
        id:
          typeof message.id === "number" || typeof message.id === "string"
            ? message.id
            : null,
      };
    default:
      return null;
  }
}

function isStrings(value: unknown) {
  return (
    value === undefined ||
    (Array.isArray(value) && value.every((item) => typeof item === "string"))
  );
}

function isText(value: unknown) {
  return value === undefined || value === null || typeof value === "string";
}

// The details as the relay sends them, read field by field.
export function isDetails(value: unknown): value is InterviewDetails {
  if (!value || typeof value !== "object") return false;
  const details = value as Record<string, unknown>;
  return (
    isText(details.business) &&
    isText(details.role) &&
    isText(details.team) &&
    isText(details.customers) &&
    isText(details.first_task) &&
    isStrings(details.time_sinks) &&
    isStrings(details.tools) &&
    isStrings(details.topics)
  );
}

function isCount(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

// The relay's call socket as the server named it: a secure socket, or a plain
// one only for a page served over plain HTTP (a local install).
export function isRelaySocketUrl(value: unknown): value is string {
  if (typeof value !== "string") return false;
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    return false;
  }
  if (url.protocol === "wss:") return true;
  return url.protocol === "ws:" && window.location.protocol === "http:";
}

// --- The call's screen ------------------------------------------------------

export type CallPhase =
  // Reading the person's latest call, for a step that opens again.
  | "checking"
  // The choice: "Talk to Otto" or "Type instead".
  | "idle"
  // The microphone, the call's start and its socket, before `ready`.
  | "starting"
  | "live"
  // A dropped socket re-attaching to its call, or a rejoin.
  | "reconnecting"
  // The call ended; what became of its words is being read.
  | "wrapping_up"
  // The call was lost; what became of its words is being read.
  | "saving"
  // The person's finish of the call waits until the server can take it:
  // the call's words, or a later call of theirs, are not settled yet.
  | "finishing"
  // Ending a live call before what the person chose next.
  | "ending_call"
  // A live call holds the interview: rejoin it or end it.
  | "held"
  | "ended";

export interface HeldCall {
  callId: string;
  canRejoin: boolean;
  // After "End that call": the typed start or the new call the live one
  // refused, or the ended call's own ending.
  then: "type" | "call" | "show";
  // This tab had the call until another tab or device rejoined it.
  wentElsewhere: boolean;
}

// The call itself is on screen: starting, live, or re-attaching.
export function isOnCallPhase(phase: CallPhase) {
  return phase === "starting" || phase === "live" || phase === "reconnecting";
}

interface CallStatus {
  phase: CallPhase;
  isWrappingUp: boolean;
  wasResumed: boolean;
  isHangingUp: boolean;
  // LiveKit is getting the call's audio back after the network changed.
  isAudioReconnecting: boolean;
}

// The line under Otto while a call runs or its words are being saved. After
// a drop nothing mentions typing until the words have an answer.
export function callStatusCopy({
  phase,
  isWrappingUp,
  wasResumed,
  isHangingUp,
  isAudioReconnecting,
}: CallStatus) {
  switch (phase) {
    case "starting":
      return "Calling Otto…";
    case "live":
      if (isHangingUp) return "Hanging up…";
      if (isAudioReconnecting) return "Reconnecting…";
      if (wasResumed) return "Reconnected";
      if (isWrappingUp) return "Otto is wrapping up";
      return "You're on the call with Otto";
    case "reconnecting":
      return "Reconnecting…";
    case "ending_call":
      return "Ending the call…";
    default:
      return null;
  }
}

// While the person is heard on a live call, the line under Otto shows that
// he is listening, over any of the live call's lines but hanging up and
// reconnecting.
export function isListeningShown({
  phase,
  isHearing,
  isHangingUp,
  isAudioReconnecting,
}: CallStatus & { isHearing: boolean }) {
  return phase === "live" && isHearing && !isHangingUp && !isAudioReconnecting;
}

// --- Finishing a call -------------------------------------------------------

export const FINISHING_LINES = [
  "Saving what you said",
  "Reading it back",
  "Building your plan",
] as const;

const FINISHING_STAGE: Partial<Record<VoiceCallStatusResponseStatus, number>> =
  {
    transcribing: 1,
    transcribed: 2,
    handing_off: 2,
    handed_off: 2,
  };

const FINISHING_PHASES = new Set<CallPhase>([
  "wrapping_up",
  "saving",
  "finishing",
]);

interface Finishing {
  phase: CallPhase;
  callStatus: VoiceCallStatusResponseStatus | null;
  endReason: string | null;
  isLeaving: boolean;
}

// What the screen says while a call's words are saved and handed off, staged
// by the status the server last reported for the call; null when nothing is
// being finished. A call that ran to its close says so at once, above the
// stage.
export function finishingOf({
  phase,
  callStatus,
  endReason,
  isLeaving,
}: Finishing) {
  const isLeavingEnded = phase === "ended" && isLeaving;
  if (!FINISHING_PHASES.has(phase) && !isLeavingEnded) return null;
  const stage = isLeavingEnded
    ? FINISHING_LINES.length - 1
    : ((callStatus && FINISHING_STAGE[callStatus]) ?? 0);
  let headline: string | null = null;
  if (phase === "saving") headline = "We lost the call.";
  else if (phase === "wrapping_up" && ranToClose(endReason))
    headline = endedCopy(endReason);
  return { headline, line: FINISHING_LINES[stage], stage };
}

// --- How a call ended -----------------------------------------------------

// A call that ran to its close: Otto's goodbye, the server's caps or the
// scope rule. Its accepted words take the interview. Every other end leaves
// the interview open: the person's Hang up, and every end that cut the call
// off.
const RAN_TO_CLOSE = new Set([
  "finished",
  "wall_clock",
  "turn_cap",
  "spend_cap",
  "scope",
]);

// The call is running, or its words are still on their way to a take: being
// transcribed, or handed off (the call routes report a call owed a hand-off
// as `handing_off`). `transcribed` alone means a confirm is awaited.
const UNSETTLED = new Set<VoiceCallStatusResponseStatus>([
  "connecting",
  "live",
  "ended",
  "transcribing",
  "handing_off",
]);

const SUPERSEDED = "superseded";
// Nothing the person said was heard on the call.
const NOTHING_HEARD = "no_usable_speech";
// Words were heard, and judged too few to set up from.
const NOT_ENOUGH_WORDS = "insufficient_content";
// The pipeline never ruled on words the call kept: the finish route hands
// them off again. Any other failure kept nothing to hand off, and is ours:
// the recording or its transcript could not be made
// (`recording_unavailable`, `transcription_unavailable`), or a failure the
// step does not know.
const HANDED_OFF_AGAIN = new Set([
  "quality_check_unavailable",
  "rate_limited",
  "personalization_unavailable",
]);

export type CallEnding =
  // "Meet your team". `path` is the one the hand-off decided; null when the
  // click must finish the call first.
  | { kind: "team"; path: "A" | null }
  // Cut off or hung up, with the words saved: "Meet your team" (a finish of
  // this call), "Call again" and "Type instead".
  | { kind: "lost"; reason: string | null }
  // Nothing the person said was heard: "Call again" and "Type instead".
  | { kind: "no_words" }
  | { kind: "insufficient" }
  // The pipeline never ruled on the words: "Try again" through the finish
  // route, beside the other ways on when the call left the interview open
  // (`leftOpen`: it was cut off, or the person hung up).
  | { kind: "retry"; leftOpen: boolean; reason: string | null }
  // Something went wrong on our side saving the call, so it kept nothing to
  // hand off: "Call again" and "Type instead".
  | { kind: "unsaved"; reason: string | null }
  // The latest call left no take (`latest`: nothing heard, or nothing
  // saved), and an earlier call's words still wait: "Meet your team" (a
  // finish of that earlier call), "Call again" and "Type instead".
  | { kind: "saved_before"; latest: "no_words" | "unsaved" }
  // Nothing is left to read of the call.
  | { kind: "missing" };

// A call that took the interview, opened by the step after it was handed
// off.
export function isReturnedEnding(
  ending: CallEnding | null,
  isFreshEnding: boolean,
) {
  return ending?.kind === "team" && ending.path === "A" && !isFreshEnding;
}

// A returned call that can be put right no more: its ending shows what
// Otto has, and asks nothing again.
export function isSettledEnding(
  ending: CallEnding | null,
  isFreshEnding: boolean,
  correctionsLeft = 0,
) {
  return isReturnedEnding(ending, isFreshEnding) && correctionsLeft === 0;
}

// The phases from the call's start to the answer on its words.
const UNDER_WAY_PHASES = new Set<CallPhase>([
  "starting",
  "live",
  "reconnecting",
  "wrapping_up",
  "saving",
  "finishing",
]);

// What the call's progress shows: the profile filling in while the call is
// under way, then the profile to confirm once a call that took the
// interview has words to confirm, kept while its finish waits; null on any
// other screen.
export type CallProgress = "live" | "confirm" | null;

export function callProgressOf({
  phase,
  ending,
  isFreshEnding,
  details,
  confirmedProfile = null,
  correctionsLeft = 0,
}: {
  phase: CallPhase;
  ending: CallEnding | null;
  isFreshEnding: boolean;
  details: InterviewDetails | null;
  confirmedProfile?: ConfirmedProfile | null;
  correctionsLeft?: number;
}): CallProgress {
  if (!ending) return UNDER_WAY_PHASES.has(phase) ? "live" : null;
  const isConfirming =
    ending.kind === "team" &&
    (phase === "ended" || phase === "finishing") &&
    confirmedRowsOf(details, confirmedProfile).length > 0 &&
    !isSettledEnding(ending, isFreshEnding, correctionsLeft);
  return isConfirming ? "confirm" : null;
}

export function ranToClose(reason: string | null | undefined) {
  return !!reason && RAN_TO_CLOSE.has(reason);
}

export function isSettled(call: VoiceCallStatusResponse) {
  return !UNSETTLED.has(call.status);
}

// How the step answers a call it reads. The record's word on who owns the
// interview comes first: a call the person's typing superseded is no screen,
// so the typed interview opens. Then, once the words have an answer, the end
// reason and the status decide the call's ending; null while the words are
// on their way. `taken` says the server named this call as the one that took
// the interview.
export function answerOf(
  call: VoiceCallStatusResponse,
  { taken = false }: { taken?: boolean } = {},
): CallEnding | "typed" | null {
  if (call.interview === "superseded") return "typed";
  if (!isSettled(call)) return null;
  const closed =
    taken || call.interview === "taken" || ranToClose(call.end_reason);
  const reason = call.end_reason ?? null;
  if (call.status === "failed") {
    const failure = failureOf(call.hand_off?.error_code ?? null);
    if (failure === "no_words") return { kind: "no_words" };
    if (failure === "insufficient") return { kind: "insufficient" };
    if (failure === "retry")
      return { kind: "retry", leftOpen: !closed, reason };
    return { kind: "unsaved", reason };
  }
  if (closed && call.status === "handed_off") {
    const outcome = call.hand_off ? voiceFinishOutcome(call.hand_off) : null;
    // Not the person's typing, read above: another take that beat this one
    // owns the interview, and leads on as an accepted take does.
    const leadsOn = outcome === "A" || outcome === "superseded";
    return { kind: "team", path: leadsOn ? "A" : null };
  }
  if (closed && call.status === "transcribed")
    return { kind: "team", path: null };
  return { kind: "lost", reason };
}

// What a finish of a call answers, read for a call: an accepted take leads
// on to the team; `superseded` says another take owns the interview, which
// the call's record tells apart (the person's typing, or a take that leads
// on); a call with no words, or too few, keeps the interview open for
// another call or for typing; a hand-off nobody ruled on is tried again
// (null).
export function voiceFinishOutcome(
  response: FinalizeResponse,
): "A" | "superseded" | "no_words" | "insufficient" | "unsaved" | null {
  if (response.status !== "failed") return "A";
  const code = response.error_code ?? null;
  if (code === SUPERSEDED) return "superseded";
  const failure = failureOf(code);
  return failure === "retry" ? null : failure;
}

// A failed hand-off, read for what the person can do next: nothing heard,
// or a verdict that the words were too few; words kept to hand off again;
// or nothing kept, through a failure of ours.
function failureOf(
  code: string | null,
): "no_words" | "insufficient" | "retry" | "unsaved" {
  if (code === NOTHING_HEARD) return "no_words";
  if (code === NOT_ENOUGH_WORDS) return "insufficient";
  if (code === null || HANDED_OFF_AGAIN.has(code)) return "retry";
  return "unsaved";
}

const ENDED_COPY: Record<string, string> = {
  finished: "That's everything Otto needed.",
  wall_clock: "That's the time we had for this call.",
  turn_cap: "That's all the questions for this call.",
  spend_cap: "That's the time we had for this call.",
  scope: "This call is only for learning about your work, so Otto ended it.",
  user_hangup: "You ended the call.",
  client_gone: "The connection dropped.",
  idle: "We didn't hear anything for a while, so the call ended.",
  vendor_error: "Otto's line dropped.",
  room_error: "The call's audio dropped.",
  server_restart: "Our server restarted during the call.",
  superseded:
    "You ended the call from another tab or device, or chose to type instead.",
  crashed: "Our server stopped during the call.",
};

// What ended the call, in a line. Otto's goodbye says it had everything it
// needed, which is not so beside a hand-off that failed: then the line only
// says Otto wrapped the call up.
export function endedCopy(
  reason: string | null | undefined,
  { handOffFailed = false }: { handOffFailed?: boolean } = {},
) {
  if (reason === "finished" && handOffFailed) {
    return "Otto wrapped up the call.";
  }
  return (reason && ENDED_COPY[reason]) || "The call ended.";
}

// --- Starting a call --------------------------------------------------------

// What the start answers once the account's voice budget is spent, which no
// wait brings back.
const VOICE_BUDGET_SPENT = "voice_budget_spent";

export type CallStartFailure =
  | { kind: "busy"; retryAfterSeconds: number | null }
  | { kind: "spent" }
  | { kind: "unavailable"; retryAfterSeconds: number | null }
  // The call started, and its audio never connected.
  | { kind: "audio" }
  // This browser cannot join a call's room.
  | { kind: "unsupported" }
  | { kind: "failed" };

export function callStartFailureOf(refusal: Refusal): CallStartFailure {
  const retryAfterSeconds = refusal.retryAfterSeconds;
  if (refusal.status === 429 && refusal.code === VOICE_BUDGET_SPENT) {
    return { kind: "spent" };
  }
  if (refusal.status === 429) return { kind: "busy", retryAfterSeconds };
  if (refusal.status === 503) return { kind: "unavailable", retryAfterSeconds };
  return { kind: "failed" };
}

export function callStartFailureCopy(failure: CallStartFailure) {
  if (failure.kind === "busy") return callWaitCopy(failure.retryAfterSeconds);
  if (failure.kind === "spent") return CALLS_SPENT_COPY;
  if (failure.kind === "unavailable") {
    const wait = failure.retryAfterSeconds
      ? describeWait(failure.retryAfterSeconds)
      : "a moment";
    return `Otto can't take calls right now. You can type instead, or try again in ${wait}.`;
  }
  if (failure.kind === "audio") {
    return "We couldn't connect the call's audio. Try again, or type instead.";
  }
  if (failure.kind === "unsupported") {
    return "This browser can't make calls. You can type instead, or call from another browser.";
  }
  return "We couldn't start the call. Try again, or type instead.";
}

export const CALLS_SPENT_COPY =
  "You've used your voice time with Otto. Typing works right now.";

// The person's calls are spent for now: when they come back, and that
// typing is open meanwhile.
export function callWaitCopy(retryAfterSeconds: number | null) {
  const wait = retryAfterSeconds
    ? `in ${describeWait(retryAfterSeconds)}`
    : "a little later";
  return `You can call Otto again ${wait}. Typing works right now.`;
}

// The call button's label while the person's calls wait.
export function callWaitLabel(seconds: number) {
  const minutes = Math.max(1, Math.ceil(seconds / 60));
  if (minutes < 60) return `Call in ${minutes} min`;
  return `Call in ${Math.ceil(minutes / 60)} hr`;
}

export type MicrophoneRefusal = "blocked" | "unavailable";

// A refused permission is the person's or the browser's settings; anything
// else (no microphone, one another app holds) is the device.
export function microphoneRefusalOf(error: unknown): MicrophoneRefusal {
  const name = errorNameOf(error);
  return name === "NotAllowedError" || name === "SecurityError"
    ? "blocked"
    : "unavailable";
}

// The `name` of what the browser threw (NotAllowedError, NotFoundError, …),
// or "" when it names none.
export function errorNameOf(error: unknown) {
  return typeof error === "object" && error !== null && "name" in error
    ? String((error as { name: unknown }).name)
    : "";
}

// A start-over by call whose microphone was refused: it never started, and
// the interview it would have set aside is as it was.
export function startOverMicrophoneCopy(refusal: MicrophoneRefusal) {
  if (refusal === "blocked") {
    return "Your browser blocked the microphone, so the call didn't start. Allow the microphone in your browser's site settings and call again, or type instead.";
  }
  return "We couldn't open your microphone, so the call didn't start. Check that it's connected and no other app is using it, then call again, or type instead.";
}

// --- Captions ---------------------------------------------------------------

export interface CaptionLine {
  id: number;
  who: "otto" | "you";
  text: string;
}

// Adds a fragment of a live caption, to the line being spoken or as a new
// line when the speaker changes or a turn has ended.
export function withCaption(
  lines: CaptionLine[],
  who: CaptionLine["who"],
  text: string,
  isNewTurn: boolean,
): CaptionLine[] {
  const last = lines.at(-1);
  if (last && last.who === who && !isNewTurn) {
    return [...lines.slice(0, -1), { ...last, text: last.text + text }];
  }
  return [...lines, { id: (last?.id ?? 0) + 1, who, text: text.trimStart() }];
}

// --- The clock ------------------------------------------------

// Seconds from *start* (epoch ms) to *end*, to a tenth, as the relay counts
// a call's length.
export function secondsBetween(start: number, end: number) {
  return Math.round(Math.max(0, end - start) / 100) / 10;
}

export function timeLeftCopy(msLeft: number) {
  const seconds = Math.max(0, Math.round(msLeft / 1000));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")} left`;
}
