import {
  endOnboardingVoiceCall,
  finishOnboardingVoiceCall,
  getLatestOnboardingVoiceCall,
  startOnboardingVoiceCall,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import type { ConfirmedProfile } from "@/app/api/__generated__/models/confirmedProfile";
import type { VoiceCallCaps } from "@/app/api/__generated__/models/voiceCallCaps";
import type { VoiceCallStartResponse } from "@/app/api/__generated__/models/voiceCallStartResponse";
import type { VoiceCallStatusResponse } from "@/app/api/__generated__/models/voiceCallStatusResponse";
import type { VoiceCallStatusResponseStatus } from "@/app/api/__generated__/models/voiceCallStatusResponseStatus";
import type { InterviewDetails } from "@/app/api/__generated__/models/interviewDetails";
import {
  type CallRoomPass,
  type CallTicket,
  forgetCallTicket,
  isCallId,
  readCallTicket,
  saveCallTicket,
} from "@/services/onboarding/voice-call-ticket";
import { useEffect, useRef, useState } from "react";
import { trackInterview } from "../../../../tracking";
import {
  FINISH_WAIT_MS,
  finishFailureOf,
  refusalOf,
  type StartFailure,
} from "../../helpers";
import {
  createCallAudio,
  createCallContext,
  createCallPlayer,
  microphoneSettingsOf,
  openMicrophone,
  releasePlayer,
} from "./audioGraph";
import { loadLiveKit } from "./callRoom";
import {
  type CallMarks,
  newCallMarks,
  reportCallStart,
  startSeconds,
} from "./callTimings";
import {
  clearTimers,
  closeContext,
  closeSocket,
  type Connection,
  endCall,
  later,
  newConnection,
  type OpenCall,
  readStatus,
  release,
  sleep,
  stopTracks,
} from "./connection";
import { endingWithEarlierTake, leavesNoTake } from "./earlierTake";
import { newOttoListening, ottoListeningSummary } from "./ottoStats";
import {
  answerOf,
  browserLanguage,
  type CallEnding,
  type CallPhase,
  type CallStartFailure,
  type CaptionLine,
  callStartFailureCopy,
  callStartFailureOf,
  ENDING_POLL_MS,
  ENDING_SLOW_POLL_MS,
  ENDING_WINDOW_MS,
  errorNameOf,
  HANGUP_FALLBACK_MS,
  type HeldCall,
  OPENING_READ_TIMEOUT_MS,
  isRelaySocketUrl,
  type MicrophoneRefusal,
  microphoneRefusalOf,
  startOverMicrophoneCopy,
  parseRelayMessage,
  REATTACH_RETRY_MS,
  REATTACH_WINDOW_MS,
  RESUMED_NOTICE_MS,
  rejoinPassOf,
  roomJoinFailureOf,
  roomPassOf,
  secondsBetween,
  START_RETRIES,
  START_RETRY_MS,
  timeLeftCopy,
  voiceFinishOutcome,
  withCaption,
  withLanguage,
} from "./helpers";
import {
  CALL_IN_PROGRESS,
  CLOSE_NO_CALL,
  CLOSE_POLICY,
  CLOSE_REPLACED,
  CLOSE_TRY_AGAIN,
  type ClientMessage,
  type RelayMessage,
} from "./protocol";
import { useCallRoom } from "./useCallRoom";
import { useMicCheck } from "./useMicCheck";
import {
  forgetUnheardCall,
  isUnheardCall,
  rememberUnheardCall,
} from "./unheardCall";
import {
  callStartBody,
  finishBodyOf,
  type ProfileEdits,
} from "../Endings/helpers";

type EndingAction =
  | "confirm"
  | "try_again"
  | "call_again"
  | "type_instead"
  | "skip"
  | "start_over"
  | "without_changes";

interface Args {
  userId: string | null;
  // Whether the step offers calls, so a step opening again reads the
  // person's latest call.
  isOffered: boolean;
  onTypeInstead: (options: {
    remember: boolean;
    isStartOver?: boolean;
  }) => void;
  // A call asked to start the typed interview over was refused: the typed
  // ending shows again, with why; null when the person's voice time is
  // spent, which the ending says on its own.
  onStartOverRefused: (message: string | null) => void;
  onLeave: (path: "A" | "B") => Promise<void>;
  onSkip: () => Promise<void>;
  onCallStarted: () => void;
  onMicrophoneRefused: (refusal: MicrophoneRefusal) => void;
  // The person has no call to pick up: the step decides what opens.
  onNoCall: () => Promise<void>;
  // The server answered a call's start saying voice is off for the person.
  onVoiceOff: () => void;
}

const SETTLED_PHASES = new Set<CallPhase>(["idle", "ended"]);

// One object, so the choice's wait is not set again on every render.
const VOICE_SPENT: CallStartFailure = { kind: "spent" };

export function useVoiceCall(args: Args) {
  const argsRef = useRef(args);
  useEffect(() => {
    argsRef.current = args;
  });
  const connRef = useRef<Connection>(newConnection());
  const callRoom = useCallRoom({
    connRef,
    onReplaced(call) {
      dropCall();
      showHeld(call.callId, "show", { wentElsewhere: true });
    },
    onLost() {
      lose();
    },
    onReconnected() {
      setResumedAt(Date.now());
      setNow(Date.now());
    },
    onOttoSound(call) {
      const marks = call.marks;
      if (!marks || marks.firstSound !== null) return;
      marks.firstSound = Date.now();
      reportStartWhenMarked(call);
    },
  });

  // After a call that heard nothing, the next one waits until the
  // microphone hears the person, and starts on its own then.
  const micCheck = useMicCheck({
    onHeard(context, player, microphone) {
      void startCall(context, player, Date.now(), microphone);
    },
    onRefused(error) {
      refuseMicrophone(error);
    },
  });

  const [phase, setPhase] = useState<CallPhase>(
    args.isOffered ? "checking" : "idle",
  );
  // A call offered only once the flag answers shows its check from the first
  // frame, not the choice for one paint before the check starts.
  const [wasOffered, setWasOffered] = useState(args.isOffered);
  if (args.isOffered && !wasOffered) {
    setWasOffered(true);
    if (phase === "idle") setPhase("checking");
  }
  const [captions, setCaptions] = useState<CaptionLine[]>([]);
  const [endsAt, setEndsAt] = useState<number | null>(null);
  const [now, setNow] = useState(0);
  const [resumedAt, setResumedAt] = useState<number | null>(null);
  const [isWrappingUp, setIsWrappingUp] = useState(false);
  const [isHalfDuplex, setIsHalfDuplex] = useState(false);
  // The words have had no answer for the whole poll window: the person may
  // type instead while it goes on.
  const [isPastWindow, setIsPastWindow] = useState(false);
  const [isHangingUp, setIsHangingUp] = useState(false);
  // The person left the call for the typed interview, which opens once the
  // call has ended.
  const [isSwitchingToTyping, setIsSwitchingToTyping] = useState(false);
  const [startFailure, setStartFailure] = useState<CallStartFailure | null>(
    null,
  );
  const [ending, setEnding] = useState<CallEnding | null>(null);
  const [endReason, setEndReason] = useState<string | null>(null);
  // The call's status as the server last reported it while its words are
  // finished: the stage the finishing screen shows.
  const [callStatus, setCallStatus] =
    useState<VoiceCallStatusResponseStatus | null>(null);
  // What the person has said: live from the relay while the call runs, for
  // the profile that fills in as they talk, then read from the call's
  // transcript of record; and when the relay last sent it.
  const [details, setDetails] = useState<InterviewDetails | null>(null);
  const [detailsReadAt, setDetailsReadAt] = useState<number | null>(null);
  // What the person changed on the ending screen, kept for a retry.
  const editsRef = useRef<ProfileEdits | null>(null);
  // Whether the person's word on the ending was "That's me".
  const confirmedRef = useRef(false);
  // For a call whose take was handed off before: the rows the person
  // confirmed, and how many more times they may put it right.
  const [confirmedProfile, setConfirmedProfile] =
    useState<ConfirmedProfile | null>(null);
  const [correctionsLeft, setCorrectionsLeft] = useState(0);
  // The edits went with the last finish, so a failure of it can go on
  // without them.
  const [hasEdits, setHasEdits] = useState(false);
  // The ending shown is of a call that was live in this page session, so
  // its card is still the person's to put right; one the step opened on
  // shows settled.
  const [isFreshEnding, setIsFreshEnding] = useState(false);
  // The next call's start sets the person's closed interview aside: the one
  // the ending on screen named, a call's or the typed interview's.
  const startOverRef = useRef<StartOverFrom | null>(null);
  // A start-over refused by the server, shown under the ending it left.
  const [startOverFailure, setStartOverFailure] = useState<string | null>(null);
  // The server said the person's voice time is used up, for the rest of
  // this page session: no ending offers another call.
  const [isVoiceSpent, setIsVoiceSpent] = useState(false);
  // The call's ending on screen when the person asked for another call,
  // put back if the server says their voice time is spent.
  const keptEndingRef = useRef<KeptEnding | null>(null);
  const [finishFailure, setFinishFailure] = useState<StartFailure | null>(null);
  const [held, setHeld] = useState<HeldCall | null>(null);
  const [isLeaving, setIsLeaving] = useState(false);
  const [levels, setLevels] = useState<MediaStream | null>(null);
  // The person's microphone carries sound while Otto is quiet.
  const [isHearing, setIsHearing] = useState(false);
  // Some call in this page session heard the person say something.
  const [wasHeard, setWasHeard] = useState(false);

  useEffect(() => {
    const conn = connRef.current;
    return () => release(conn);
  }, []);

  // A step that opens again picks up the person's latest call, once.
  useEffect(() => {
    const conn = connRef.current;
    if (!args.isOffered || conn.hasChecked) return;
    conn.hasChecked = true;
    void checkLatestCall();
  });

  const isClockRunning = phase === "live" || phase === "reconnecting";
  useEffect(() => {
    if (!isClockRunning) return;
    const timer = setInterval(() => setNow(Date.now()), 1_000);
    return () => clearInterval(timer);
  }, [isClockRunning]);

  // The step opening again reads the person's latest call before anything
  // typed, so turns typed before a call never hide the call that took the
  // interview: a live call is offered to rejoin; the record's word on the
  // interview decides next; then how the call ended.
  async function checkLatestCall() {
    const conn = connRef.current;
    const attempt = ++conn.attempt;
    setPhase("checking");
    const call = await readLatestCall();
    if (attempt !== conn.attempt) return;
    if (!call) {
      await argsRef.current.onNoCall();
      if (attempt === conn.attempt) setPhase("idle");
      return;
    }
    if (call.status === "connecting" || call.status === "live") {
      showHeld(call.call_id, "show");
      return;
    }
    conn.shownCallId = call.call_id;
    setEndReason(call.end_reason ?? null);
    const answer = answerOf(call);
    if (answer === "typed") {
      openTypedForLaterTake();
      return;
    }
    if (answer) {
      settle(answer, call);
      return;
    }
    setPhase("wrapping_up");
    void awaitEnding(call.call_id);
  }

  // The person's latest call as the server reads it, looking back past calls
  // that left no take; null with none yet, none that can be read, or no
  // answer in time.
  async function readLatestCall() {
    const giveUp = new AbortController();
    const timer = setTimeout(() => giveUp.abort(), OPENING_READ_TIMEOUT_MS);
    try {
      const response = await getLatestOnboardingVoiceCall({
        signal: giveUp.signal,
      });
      return response.status === 200 ? response.data : null;
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  // A take the person made after the call owns the interview: the call is
  // no screen of its own, and the typed interview opens.
  function openTypedForLaterTake() {
    const conn = connRef.current;
    conn.poll += 1;
    resetView();
    setPhase("idle");
    argsRef.current.onTypeInstead({ remember: true });
  }

  // --- Starting a call ------------------------------------------------------

  function talk() {
    if (isUnheardCall(argsRef.current.userId)) {
      micCheck.open();
      return;
    }
    callNow();
  }

  // Talk to Otto on the choice.
  function chooseTalk() {
    trackInterview("interview_mode_chosen", { mode: "voice" });
    keptEndingRef.current = null;
    talk();
  }

  // Type instead on the choice or the microphone check.
  async function chooseTyping() {
    trackInterview("interview_mode_chosen", { mode: "text" });
    await typeInstead();
  }

  function callNow() {
    const clicked = Date.now();
    const context = createCallContext();
    void startCall(context, createCallPlayer(context), clicked);
  }

  // *heard* is a microphone the check opened, which the call takes over.
  async function startCall(
    context: AudioContext,
    player: HTMLAudioElement,
    clicked: number,
    heard: MediaStream | null = null,
  ) {
    const conn = connRef.current;
    const attempt = beginAttempt();
    setHeld(null);
    setStartOverFailure(null);
    setPhase("starting");
    // The room's SDK downloads while the microphone is asked for.
    const sdk = loadLiveKit().then(
      (livekit) => livekit,
      () => null,
    );
    // The call begins on the click: the relay opens it while the browser
    // asks for the microphone, and sends the model nothing until the
    // microphone is in the call's room. A start-over sets the interview
    // aside as it starts, so it waits for the microphone.
    const isStartOver = startOverRef.current !== null;
    const begun = isStartOver
      ? null
      : beginCall(attempt, sdk, newCallMarks(clicked));
    let microphone: MediaStream;
    try {
      microphone = heard ?? (await openMicrophone());
    } catch (error) {
      releasePlayer(player);
      closeContext(context);
      if (attempt !== conn.attempt) return;
      // A refused prompt ends the call it started, or is about to.
      conn.attempt += 1;
      void begun?.then((call) => call && endUnheardCall(call));
      if (isStartOver) {
        refuseStartOverMicrophone(error);
        return;
      }
      refuseMicrophone(error);
      return;
    }
    const granted = Date.now();
    const call = await callForMicrophone(attempt, sdk, begun, granted);
    if (!call) {
      stopTracks(microphone);
      releasePlayer(player);
      closeContext(context);
      return;
    }
    call.microphone = microphoneSettingsOf(microphone);
    attachAudio(context, microphone, { isOttoHeard: false });
    // A join LiveKit refuses, fails or takes too long over is a call that
    // never starts.
    const isInRoom = await callRoom.enterRoom(
      call,
      call.room,
      microphone,
      player,
      (error) => abandonStart(call, roomJoinFailureOf(error)),
    );
    if (!isInRoom || conn.call !== call || !call.marks) return;
    call.marks.joined = Date.now();
    reportStartWhenMarked(call);
  }

  // The call the microphone granted at *granted* joins: the one the click
  // began, or a fresh one begun now and timed from the grant, when the click
  // began none (a start-over) or the relay gave the click's up while the
  // browser asked. Null when neither is this attempt's to join.
  async function callForMicrophone(
    attempt: number,
    sdk: Promise<Awaited<ReturnType<typeof loadLiveKit>> | null>,
    clickStart: Promise<OpenCall | null> | null,
    granted: number,
  ) {
    const conn = connRef.current;
    const begun = clickStart ? await clickStart : null;
    if (attempt !== conn.attempt || (clickStart && !begun)) return null;
    if (begun && !begun.isLapsed) {
      if (conn.call !== begun || !begun.marks) return null;
      begun.marks.granted = granted;
      return begun;
    }
    const marks = newCallMarks(granted);
    marks.granted = granted;
    const fresh = await beginCall(attempt, sdk, marks);
    return fresh && conn.call === fresh ? fresh : null;
  }

  // A call's start goes to Sentry once its last step is marked: the page in
  // the room, the relay's `ready` and Otto's first sound come in any order,
  // each once.
  function reportStartWhenMarked(call: OpenCall) {
    const marks = call.marks;
    if (!marks || marks.joined === null || marks.ready === null) return;
    if (marks.firstSound !== null) reportCallStart(call.callId, marks);
  }

  // Starts a call once this browser can make one, and opens the relay's
  // socket for it: the call, or null with the reason shown. A browser that
  // cannot make the call never spends one, and a start the person has moved
  // on from meanwhile is ended at once.
  async function beginCall(
    attempt: number,
    sdk: Promise<Awaited<ReturnType<typeof loadLiveKit>> | null>,
    marks: CallMarks,
  ) {
    const conn = connRef.current;
    const livekit = await sdk;
    if (attempt !== conn.attempt) return null;
    if (!livekit?.isBrowserSupported()) {
      cannotCall(livekit ? "unsupported" : "failed");
      return null;
    }
    const minted = await mintCall(attempt);
    if (!minted) return null;
    if (attempt !== conn.attempt) {
      void endOnboardingVoiceCall(minted.started.call_id).catch(
        () => undefined,
      );
      return null;
    }
    marks.minted = Date.now();
    argsRef.current.onCallStarted();
    return openCall(minted.started, minted.room, marks);
  }

  // Asks the server for a call: the call it started and its room, or null
  // with the refusal shown.
  async function mintCall(attempt: number) {
    const conn = connRef.current;
    const startOver = startOverRef.current;
    startOverRef.current = null;
    const kept = keptEndingRef.current;
    keptEndingRef.current = null;
    try {
      const response = await startOnboardingVoiceCall(
        withLanguage(callStartBody(startOver?.id ?? null), browserLanguage()),
      );
      const named = response.status === 200 ? response.data : null;
      const room = named ? roomPassOf(named.room) : null;
      if (
        !named ||
        !room ||
        !isCallId(named.call_id) ||
        !isRelaySocketUrl(named.relay_url)
      ) {
        throw new Error("No call started");
      }
      return { started: named, room };
    } catch (error) {
      if (attempt === conn.attempt) refuseStart(error, startOver, kept);
      return null;
    }
  }

  // The page's call from its start, with the relay's socket open: the relay
  // opens the call while the browser joins its room, and is ready once this
  // browser's microphone is in the room and it has taken Otto's track.
  function openCall(
    started: VoiceCallStartResponse,
    room: CallRoomPass,
    marks: CallMarks,
  ) {
    const conn = connRef.current;
    const call: OpenCall = {
      callId: started.call_id,
      relayUrl: started.relay_url,
      caps: started.caps,
      ticket: null,
      startedAt: null,
      turnsLeft: started.caps.max_agent_turns,
      turns: 0,
      room,
      marks,
      listening: newOttoListening(),
      microphone: null,
      isLapsed: false,
    };
    conn.call = call;
    conn.shownCallId = started.call_id;
    conn.startRetries = 0;
    openSocket({ type: "start", token: started.token });
    return call;
  }

  // A call started for a microphone the browser never gave: let go, and
  // ended through the REST API so its room closes now.
  function endUnheardCall(call: OpenCall) {
    if (connRef.current.call === call) dropCall();
    void endOnboardingVoiceCall(call.callId).catch(() => undefined);
  }

  // This browser cannot join a call's room, or the room's SDK did not load.
  function cannotCall(kind: "unsupported" | "failed") {
    trackInterview("voice_interview_start_failed", {
      stage: "browser",
      why: kind === "unsupported" ? "unsupported" : "sdk",
    });
    setStartFailure({ kind });
    setPhase("idle");
  }

  // The browser could not get into the call's room: the call never started,
  // and is ended so its room closes now; the choice shows again.
  function abandonStart(call: OpenCall, why: string) {
    trackInterview("voice_interview_start_failed", { stage: "room", why });
    dropCall();
    void endOnboardingVoiceCall(call.callId).catch(() => undefined);
    setStartFailure({ kind: "audio" });
    setPhase("idle");
  }

  function refuseMicrophone(error: unknown) {
    const refusal = microphoneRefusalOf(error);
    reportMicrophoneFailed(error);
    if (refusal === "blocked") trackInterview("voice_interview_mic_denied");
    setPhase("idle");
    argsRef.current.onMicrophoneRefused(refusal);
  }

  // A start-over whose microphone was refused sent nothing: the interview
  // is as it was.
  function refuseStartOverMicrophone(error: unknown) {
    const startOver = startOverRef.current;
    startOverRef.current = null;
    const refusal = microphoneRefusalOf(error);
    reportMicrophoneFailed(error);
    if (refusal === "blocked") trackInterview("voice_interview_mic_denied");
    if (startOver) refuseStartOver(startOver, startOverMicrophoneCopy(refusal));
  }

  // A refused start-over leaves the interview as it was: its ending shows
  // again, with why, and never the choice and its Skip.
  function refuseStartOver(startOver: StartOverFrom, message: string | null) {
    if (startOver.from === "call" && startOver.id) {
      showTakenBy(startOver.id);
      setStartOverFailure(message);
      return;
    }
    setPhase("idle");
    argsRef.current.onStartOverRefused(message);
  }

  // *kept* is the call's ending the person asked for this call from.
  function refuseStart(
    error: unknown,
    startOver: StartOverFrom | null,
    kept: KeptEnding | null,
  ) {
    const refusal = refusalOf(error);
    const heldBy = refusal.heldBy;
    if (heldBy?.kind === "call_in_progress") {
      showHeld(heldBy.callId, "call");
      return;
    }
    if (heldBy?.kind === "closed" && heldBy.callId) {
      showTakenBy(heldBy.callId);
      return;
    }
    // Voice is off for this person, or their typed interview is over: the
    // typed step is the way on, without a word about it.
    if (!startOver && (refusal.status === 404 || heldBy?.kind === "closed")) {
      if (refusal.status === 404) {
        trackInterview("voice_interview_start_failed", {
          stage: "server",
          why: "off",
        });
        argsRef.current.onVoiceOff();
      }
      setPhase("idle");
      argsRef.current.onTypeInstead({ remember: true });
      return;
    }
    const failure = callStartFailureOf(refusal);
    trackInterview("voice_interview_start_failed", {
      stage: "server",
      why: failure.kind,
    });
    // Spent for good: the ending the person called from stays theirs, with
    // its ways on that need no call, rather than the choice, whose Skip and
    // typing would replace what the call kept.
    if (failure.kind === "spent") {
      setIsVoiceSpent(true);
      if (kept) {
        putBackEnding(kept);
        return;
      }
    }
    if (startOver) {
      refuseStartOver(
        startOver,
        failure.kind === "spent" ? null : callStartFailureCopy(failure),
      );
      return;
    }
    setStartFailure(failure);
    setPhase("idle");
  }

  // The ending as it was when the person asked for another call. The
  // microphone that call asked for is let go when it comes.
  function putBackEnding(kept: KeptEnding) {
    const conn = connRef.current;
    conn.attempt += 1;
    setCaptions(kept.captions);
    setEnding(kept.ending);
    setEndReason(kept.endReason);
    setCallStatus(kept.callStatus);
    setDetails(kept.details);
    setDetailsReadAt(kept.detailsReadAt);
    setConfirmedProfile(kept.confirmedProfile);
    setCorrectionsLeft(kept.correctionsLeft);
    setIsFreshEnding(kept.isFreshEnding);
    setPhase("ended");
  }

  // The call's ending on screen, to put back should the next call be
  // refused for spent voice time; null when none shows.
  function keepEnding(): KeptEnding | null {
    if (phase !== "ended" || !ending) return null;
    return {
      ending,
      endReason,
      callStatus,
      details,
      detailsReadAt,
      confirmedProfile,
      correctionsLeft,
      isFreshEnding,
      captions,
    };
  }

  function reportMicrophoneFailed(error: unknown) {
    trackInterview("voice_interview_mic_failed", {
      error_name: errorNameOf(error),
    });
  }

  // A rejoined call is past Otto's first turn, so the person may be heard
  // on it at once. A call's audio stops being heard as it is muted or
  // closed, and reads nothing after.
  function attachAudio(
    context: AudioContext,
    microphone: MediaStream,
    { isOttoHeard }: { isOttoHeard: boolean },
  ) {
    const audio = createCallAudio(context, microphone, {
      isOttoHeard,
      onHearing: setIsHearing,
    });
    connRef.current.audio = audio;
    setLevels(audio.levels);
  }

  // --- The call's socket ----------------------------------------------------

  function openSocket(first: ClientMessage) {
    const conn = connRef.current;
    const call = conn.call;
    if (!call) return;
    conn.relayError = null;
    let socket: WebSocket;
    try {
      socket = new WebSocket(call.relayUrl);
    } catch {
      onSocketClosed(1006, first);
      return;
    }
    conn.socket = socket;
    socket.onopen = () => {
      if (conn.socket === socket) socket.send(JSON.stringify(first));
    };
    socket.onmessage = (event: MessageEvent<unknown>) => {
      if (conn.socket !== socket || typeof event.data !== "string") return;
      const message = parseRelayMessage(event.data);
      if (message) onMessage(message);
    };
    socket.onclose = (event: CloseEvent) => {
      if (conn.socket !== socket) return;
      conn.socket = null;
      onSocketClosed(event.code, first);
    };
  }

  function onMessage(message: RelayMessage) {
    const conn = connRef.current;
    switch (message.type) {
      case "ready":
        onReady(message.caps, message.resume);
        return;
      case "agent_text":
        addCaption("otto", message.text);
        return;
      case "user_text":
        forgetUnheardCall();
        setWasHeard(true);
        addCaption("you", message.text);
        return;
      case "turn_complete":
        onTurnComplete(message.turns_left);
        return;
      case "wrap_up":
        setIsWrappingUp(true);
        return;
      case "details":
        setDetails(message.details);
        setDetailsReadAt(Date.now());
        return;
      case "duplex":
        trackInterview("voice_interview_echo", { by: message.by });
        setIsHalfDuplex(true);
        return;
      case "resumed":
        onResumed(message.gap_s);
        return;
      case "ended":
        onEnded(message.reason, message.elapsed_s);
        return;
      case "error":
        conn.relayError = {
          error: message.error,
          callId: message.call_id ?? null,
        };
        return;
      default:
        return;
    }
  }

  function onReady(caps: VoiceCallCaps, ticket: string) {
    const conn = connRef.current;
    const call = conn.call;
    if (!call) return;
    const startedAt = Date.now();
    call.ticket = ticket;
    call.caps = caps;
    call.startedAt = startedAt;
    call.turnsLeft = caps.max_agent_turns;
    conn.isReady = true;
    conn.dropDeadline = null;
    keepTicket(call);
    setNow(startedAt);
    setEndsAt(startedAt + caps.max_call_s * 1000);
    setPhase("live");
    const marks = call.marks;
    if (marks && marks.ready === null) {
      marks.ready = startedAt;
      reportStartWhenMarked(call);
    }
    trackInterview("interview_started", {
      mode: "voice",
      ...(marks ? startSeconds(marks) : {}),
      ...(call.microphone ?? {}),
    });
  }

  function addCaption(who: CaptionLine["who"], text: string) {
    const conn = connRef.current;
    const isNewTurn = conn.isNewTurn;
    conn.isNewTurn = false;
    setCaptions((lines) => withCaption(lines, who, text, isNewTurn));
  }

  function onTurnComplete(left: number) {
    const conn = connRef.current;
    conn.isNewTurn = true;
    const call = conn.call;
    if (call) {
      call.turns += 1;
      call.turnsLeft = left;
      keepTicket(call);
    }
  }

  function onResumed(gapS: number) {
    const conn = connRef.current;
    conn.isReady = true;
    conn.dropDeadline = null;
    // A Hang up the drop may have swallowed is said again.
    if (conn.isHangingUp) {
      conn.socket?.send(
        JSON.stringify({ type: "hangup" } satisfies ClientMessage),
      );
    }
    setHeld(null);
    setResumedAt(Date.now());
    setNow(Date.now());
    setPhase("live");
    trackInterview("voice_interview_resumed", { gap_s: gapS });
  }

  function onEnded(reason: string, elapsedS: number) {
    const conn = connRef.current;
    const call = conn.call;
    // Ended before it went live: the relay could not open the call. Nothing
    // was said, so the choice shows again, as for a room never joined.
    if (call && !call.ticket) {
      // Past the relay's wait for the browser while it still asked for the
      // microphone: nothing failed, and the grant starts a fresh call.
      if (call.microphone === null && reason === "client_gone") {
        call.isLapsed = true;
        dropCall();
        return;
      }
      trackInterview("voice_interview_start_failed", {
        stage: "relay",
        why: reason,
      });
      dropCall();
      setStartFailure({ kind: "audio" });
      setPhase("idle");
      return;
    }
    conn.call = null;
    conn.isReady = false;
    conn.isHangingUp = false;
    conn.dropDeadline = null;
    clearTimers(conn);
    finishAudio();
    callRoom.finishRoom();
    forgetTicket();
    setIsHangingUp(false);
    setIsWrappingUp(false);
    setEndReason(reason);
    setPhase("wrapping_up");
    if (call) conn.endedHere = call.callId;
    trackInterview("interview_ended", {
      mode: "voice",
      reason,
      elapsed_s: elapsedS,
      turns: call?.turns ?? 0,
      ...ottoListeningSummary(call?.listening),
    });
    if (call) void awaitEnding(call.callId);
  }

  function onSocketClosed(code: number, first: ClientMessage) {
    const conn = connRef.current;
    const call = conn.call;
    // The call ended, or this page let it go.
    if (!call) return;
    conn.isReady = false;
    // Another tab or device rejoined the call: it goes on there, and this
    // tab lets it go rather than taking it back.
    if (code === CLOSE_REPLACED) {
      dropCall();
      showHeld(call.callId, "show", { wentElsewhere: true });
      return;
    }
    if (!call.ticket) {
      onStartClosed(code, first);
      return;
    }
    if (code === CLOSE_NO_CALL || code === CLOSE_POLICY) {
      lose();
      return;
    }
    reattach();
  }

  // The socket closed before the call went live.
  function onStartClosed(code: number, first: ClientMessage) {
    const conn = connRef.current;
    const call = conn.call;
    const relayError = conn.relayError;
    if (relayError?.error === CALL_IN_PROGRESS && isCallId(relayError.callId)) {
      dropCall();
      showHeld(relayError.callId, "call");
      return;
    }
    if (code === CLOSE_TRY_AGAIN && conn.startRetries < START_RETRIES) {
      conn.startRetries += 1;
      later(
        conn,
        () => {
          if (conn.call === call) openSocket(first);
        },
        START_RETRY_MS,
      );
      return;
    }
    trackInterview("voice_interview_start_failed", {
      stage: "socket",
      why: code ? String(code) : "closed",
    });
    dropCall();
    setStartFailure(
      code === CLOSE_TRY_AGAIN
        ? { kind: "unavailable", retryAfterSeconds: null }
        : { kind: "failed" },
    );
    setPhase("idle");
  }

  // A live call's socket dropped: re-attach with the ticket while the relay
  // holds the call for it.
  function reattach() {
    const conn = connRef.current;
    const call = conn.call;
    if (!call?.ticket) return;
    if (conn.dropDeadline === null) openDropWindow(call);
    if (conn.dropDeadline !== null && Date.now() >= conn.dropDeadline) {
      lose();
      return;
    }
    const ticket = call.ticket;
    later(
      conn,
      () => {
        if (conn.call === call && !conn.isReady && conn.socket === null) {
          openSocket({ type: "resume", ticket });
        }
      },
      REATTACH_RETRY_MS,
    );
  }

  function openDropWindow(call: OpenCall) {
    const conn = connRef.current;
    const drop = ++conn.drop;
    conn.droppedAt = Date.now();
    conn.dropDeadline = Date.now() + REATTACH_WINDOW_MS;
    setResumedAt(null);
    setPhase("reconnecting");
    later(
      conn,
      () => {
        if (conn.drop === drop && conn.call === call && !conn.isReady) lose();
      },
      REATTACH_WINDOW_MS,
    );
  }

  // The call could not be re-attached. Its words may still be taken, so the
  // step waits for their answer before it offers anything else.
  function lose() {
    const conn = connRef.current;
    const call = conn.call;
    if (!call) return;
    conn.lostCall = {
      turns: call.turns,
      startedAt: call.startedAt,
      droppedAt: conn.droppedAt ?? Date.now(),
      reason: null,
      listening: call.listening,
    };
    conn.call = null;
    conn.isReady = false;
    conn.isHangingUp = false;
    conn.dropDeadline = null;
    clearTimers(conn);
    closeSocket(conn);
    callRoom.leave();
    finishAudio();
    forgetTicket();
    setIsHangingUp(false);
    setIsWrappingUp(false);
    setPhase("saving");
    void awaitEnding(call.callId);
  }

  // --- What became of the call's words ------------------------------------

  // Reads the call until its words have an answer. Past the window the
  // screen offers "Type instead" beside the wait, and the read goes on until
  // the person takes it: from then on the server settles who owns the
  // interview, not this screen.
  async function awaitEnding(callId: string) {
    const conn = connRef.current;
    const poll = ++conn.poll;
    conn.shownCallId = callId;
    setIsPastWindow(false);
    const windowEndsAt = Date.now() + ENDING_WINDOW_MS;
    for (;;) {
      const call = await readStatus(callId);
      if (poll !== conn.poll) return;
      if (call === "missing") {
        // A call named as the interview's take whose record has expired:
        // its hand-off ran long ago.
        settle(
          conn.taken ? { kind: "team", path: "A" } : { kind: "missing" },
          null,
        );
        return;
      }
      // What ended a lost call, for its report should the person type
      // before its words have an answer.
      if (call) setCallStatus(call.status);
      if (call?.end_reason && conn.lostCall) {
        conn.lostCall.reason = call.end_reason;
      }
      const answer = call ? answerOf(call, { taken: conn.taken }) : null;
      if (answer === "typed") {
        openTypedForLaterTake();
        return;
      }
      if (answer && call) {
        await settleCall(answer, call, poll);
        return;
      }
      const isPastWindow = Date.now() >= windowEndsAt;
      if (isPastWindow) setIsPastWindow(true);
      await sleep(isPastWindow ? ENDING_SLOW_POLL_MS : ENDING_POLL_MS);
      if (poll !== conn.poll) return;
    }
  }

  // A call that left no take settles beside the take before it, as a reload
  // shows it: the server's read of the latest call looks back past such
  // calls, and an earlier call whose words still wait is the one the ending
  // then finishes.
  async function settleCall(
    answer: CallEnding,
    call: VoiceCallStatusResponse,
    poll: number,
  ) {
    const conn = connRef.current;
    // Remembered from the call's own answer: an earlier take may stand in
    // for its ending, and the next call still checks the microphone first.
    if (answer.kind === "no_words") {
      rememberUnheardCall(argsRef.current.userId);
    }
    let earlier: VoiceCallStatusResponse | null = null;
    if (leavesNoTake(answer)) {
      const latest = await readLatestCall();
      if (poll !== conn.poll) return;
      // The person's typing owns the interview: the typed interview opens.
      if (latest && answerOf(latest) === "typed") {
        openTypedForLaterTake();
        return;
      }
      if (latest && latest.call_id !== call.call_id) earlier = latest;
    }
    const shown = endingWithEarlierTake(answer, earlier);
    if (shown === answer || !earlier) {
      settle(answer, call);
      return;
    }
    reportLostCall(call.end_reason ?? null);
    conn.shownCallId = earlier.call_id;
    settle(shown, shown.kind === "saved_before" ? call : earlier);
  }

  // A call lost on the way is reported ended once with what ended it, its
  // length up to the drop, and the turns heard before it.
  function reportLostCall(reason: string | null) {
    const conn = connRef.current;
    const lost = conn.lostCall;
    if (!lost) return;
    conn.lostCall = null;
    trackInterview("interview_ended", {
      mode: "voice",
      reason,
      elapsed_s: lost.startedAt
        ? secondsBetween(lost.startedAt, lost.droppedAt)
        : null,
      turns: lost.turns,
      ...ottoListeningSummary(lost.listening),
    });
  }

  function settle(next: CallEnding, call: VoiceCallStatusResponse | null) {
    const conn = connRef.current;
    if (call?.end_reason) {
      reportLostCall(call.end_reason);
      setEndReason(call.end_reason);
    }
    if (call?.details) setDetails(call.details);
    if (call) {
      setConfirmedProfile(call.confirmed_profile ?? null);
      setCorrectionsLeft(call.corrections_left ?? 0);
    }
    if (next.kind === "no_words") {
      rememberUnheardCall(argsRef.current.userId);
    }
    setEnding(next);
    setFinishFailure(null);
    setIsFreshEnding(
      conn.shownCallId !== null && conn.endedHere === conn.shownCallId,
    );
    setPhase("ended");
    trackInterview(
      "ending_shown",
      { mode: "voice", ending: next.kind },
      {
        oncePerTabKey: `voice_ending_shown_${conn.shownCallId ?? "none"}_${next.kind}`,
      },
    );
  }

  // --- The person's choices -------------------------------------------------

  // The person's own close. The microphone and Otto stop at once; a
  // re-attach says it again; and a relay that has not ended the call a few
  // seconds later is asked to through the REST API.
  function hangUp() {
    const conn = connRef.current;
    const call = conn.call;
    const socket = conn.socket;
    if (!call || conn.isHangingUp) return;
    const isOpen = conn.isReady && socket?.readyState === WebSocket.OPEN;
    // A call whose socket is re-attaching is hung up too: the microphone
    // stops now, the re-attach says Hang up again, and the end route ends
    // the call if the socket never comes back.
    const isReattaching = call.ticket !== null && conn.dropDeadline !== null;
    if (!isOpen && !isReattaching) return;
    conn.isHangingUp = true;
    setIsHangingUp(true);
    conn.audio?.mute();
    conn.room?.mute();
    conn.room?.silence();
    if (isOpen) {
      socket.send(JSON.stringify({ type: "hangup" } satisfies ClientMessage));
    }
    later(
      conn,
      () => {
        if (conn.call === call) {
          void endOnboardingVoiceCall(call.callId).catch(() => undefined);
        }
      },
      HANGUP_FALLBACK_MS,
    );
  }

  // Leaves the call for the typed interview. A live call is ended first, so
  // its words are kept as a call cut off, and the typed interview opens.
  async function typeInstead({
    isStartOver = false,
  }: { isStartOver?: boolean } = {}) {
    const conn = connRef.current;
    micCheck.cancel();
    keptEndingRef.current = null;
    if (phase === "ended") trackEndingAction("type_instead");
    const attempt = ++conn.attempt;
    conn.poll += 1;
    // A finish waiting on the server is let go: the typed interview takes
    // over from here.
    conn.isLeaving = false;
    setIsLeaving(false);
    const call = conn.call;
    if (call) {
      if (call.ticket) {
        trackInterview("interview_ended", {
          mode: "voice",
          reason: "type_instead",
          elapsed_s: call.startedAt
            ? secondsBetween(call.startedAt, Date.now())
            : null,
          turns: call.turns,
          ...ottoListeningSummary(call.listening),
        });
      }
      dropCall();
      forgetTicket();
      setIsSwitchingToTyping(true);
      setPhase("ending_call");
      await endCall(call.callId);
      setIsSwitchingToTyping(false);
      if (attempt !== conn.attempt) return;
    } else if (conn.lostCall) {
      // Lost before its words had an answer: reported with what the reads
      // last said ended it.
      reportLostCall(conn.lostCall.reason);
    }
    resetView();
    setStartOverFailure(null);
    setPhase("idle");
    argsRef.current.onTypeInstead({ remember: true, isStartOver });
  }

  // After a call that heard nothing, the microphone is checked first.
  function callAgain() {
    trackEndingAction("call_again");
    keptEndingRef.current = keepEnding();
    if (ending?.kind === "no_words") {
      micCheck.open();
      return;
    }
    talk();
  }

  function openStartOver() {
    trackEndingAction("start_over");
  }

  // A new call in place of the interview that is over: started on the
  // click, which its audio needs, from this screen, or from the typed
  // interview's ending, which names its session.
  function startOverByCall(typedSessionId?: string | null) {
    const conn = connRef.current;
    startOverRef.current =
      typedSessionId === undefined
        ? { from: "call", id: conn.shownCallId }
        : { from: "typed", id: typedSessionId };
    keptEndingRef.current = typedSessionId === undefined ? keepEnding() : null;
    setStartOverFailure(null);
    conn.hasChecked = true;
    trackEndingAction("call_again");
    callNow();
  }

  // A fresh typed interview in place of the call's: the step asks the
  // server first, and this ending stays until it agrees (clearEnding).
  function startOverByTyping() {
    trackEndingAction("type_instead");
    setStartOverFailure(null);
    argsRef.current.onTypeInstead({ remember: true, isStartOver: true });
  }

  // The typed interview took over from the call's ending.
  function clearEnding() {
    const conn = connRef.current;
    conn.attempt += 1;
    conn.poll += 1;
    resetView();
    setStartOverFailure(null);
    setPhase("idle");
  }

  function refuseStartOverByTyping(message: string) {
    setStartOverFailure(message);
  }

  // The call whose ending is on screen, which a start-over sets aside.
  function shownCallId() {
    return connRef.current.shownCallId;
  }

  async function skip() {
    trackEndingAction("skip");
    await argsRef.current.onSkip();
  }

  // The ending's button. A take already handed off leads on at once; the
  // profile card's edits go to the server first, as a correction of it,
  // with the card kept up while they wait.
  async function meetTeam(
    edits: ProfileEdits | null = null,
    { isConfirmed = false }: { isConfirmed?: boolean } = {},
  ) {
    const conn = connRef.current;
    if (conn.isLeaving || !ending) return;
    editsRef.current = edits;
    confirmedRef.current = isConfirmed;
    setHasEdits(!!edits);
    trackEndingAction("confirm");
    if (ending.kind === "team" && ending.path && !edits) {
      conn.isLeaving = true;
      setIsLeaving(true);
      if (isConfirmed && conn.shownCallId) {
        void finishOnboardingVoiceCall(conn.shownCallId, {
          confirmed: true,
        }).catch(() => undefined);
      }
      await argsRef.current.onLeave(ending.path);
      return;
    }
    if (conn.shownCallId) {
      await finishCall(conn.shownCallId, { keepsEnding: !!edits });
    }
  }

  // The edits could not be saved: the person goes on without them.
  async function leaveWithoutChanges() {
    const conn = connRef.current;
    if (conn.isLeaving || !ending) return;
    trackEndingAction("without_changes");
    editsRef.current = null;
    confirmedRef.current = false;
    setHasEdits(false);
    if (ending.kind === "team" && ending.path) {
      conn.isLeaving = true;
      setIsLeaving(true);
      await argsRef.current.onLeave(ending.path);
      return;
    }
    if (conn.shownCallId) await finishCall(conn.shownCallId);
  }

  async function retryFinish() {
    const conn = connRef.current;
    if (conn.isLeaving || !conn.shownCallId) return;
    trackEndingAction("try_again");
    await finishCall(conn.shownCallId);
  }

  // The person's word on the call's take: hand off what it kept, correct it
  // with their edits, or answer the hand-off as it stands, and read the
  // answer for a call. A finish the server cannot take yet (409: the call's
  // words, a later call of the person's, or the take a correction corrects,
  // are not settled) is waited out and asked again, never shown as an
  // error; `keepsEnding` keeps the ending on screen meanwhile, so the edits
  // on it stay, and that wait ends after a while with the way on without
  // them.
  async function finishCall(
    callId: string,
    { keepsEnding = false }: { keepsEnding?: boolean } = {},
  ) {
    const conn = connRef.current;
    const attempt = ++conn.attempt;
    const poll = ++conn.poll;
    conn.isLeaving = true;
    setIsLeaving(true);
    setFinishFailure(null);
    const windowEndsAt = Date.now() + ENDING_WINDOW_MS;
    const editsWaitEndsAt = keepsEnding ? Date.now() + FINISH_WAIT_MS : null;
    let outcome: ReturnType<typeof voiceFinishOutcome> = null;
    for (;;) {
      try {
        const response = await finishOnboardingVoiceCall(
          callId,
          finishBodyOf(editsRef.current, confirmedRef.current),
        );
        outcome =
          response.status === 200 ? voiceFinishOutcome(response.data) : null;
        break;
      } catch (error) {
        // The step went away, or the person typed instead, meanwhile.
        if (attempt !== conn.attempt || poll !== conn.poll) return;
        const isPastEditsWait =
          editsWaitEndsAt !== null && Date.now() >= editsWaitEndsAt;
        if (refusalOf(error).status !== 409 || isPastEditsWait) {
          stopFinishing(finishFailureOf(error));
          return;
        }
      }
      if (!keepsEnding) setPhase("finishing");
      const isPastWindow = Date.now() >= windowEndsAt;
      setIsPastWindow(isPastWindow);
      await sleep(isPastWindow ? ENDING_SLOW_POLL_MS : ENDING_POLL_MS);
      if (attempt !== conn.attempt || poll !== conn.poll) return;
    }
    if (attempt !== conn.attempt || poll !== conn.poll) return;
    setIsPastWindow(false);
    if (outcome === "superseded") {
      // Another take owns the interview, and the call's record says whose:
      // the person's typing opens the typed interview; any other leads on.
      const call = await readStatus(callId);
      if (attempt !== conn.attempt || poll !== conn.poll) return;
      if (call === null) {
        stopFinishing({ kind: "failed" });
        return;
      }
      if (call !== "missing" && answerOf(call) === "typed") {
        conn.isLeaving = false;
        setIsLeaving(false);
        openTypedForLaterTake();
        return;
      }
      outcome = "A";
    }
    if (outcome === "A") {
      await argsRef.current.onLeave("A");
      return;
    }
    conn.isLeaving = false;
    setIsLeaving(false);
    if (outcome === "no_words") {
      settle({ kind: "no_words" }, null);
      return;
    }
    if (outcome === "insufficient") {
      settle({ kind: "insufficient" }, null);
      return;
    }
    if (outcome === "unsaved") {
      settle({ kind: "unsaved", reason: endReason }, null);
      return;
    }
    stopFinishing({ kind: "failed" });
  }

  // A finish that cannot go on: back to the call's ending, saying why.
  function stopFinishing(failure: StartFailure) {
    trackInterview("interview_finish_failed", {
      mode: "voice",
      kind: failure.kind,
    });
    const conn = connRef.current;
    conn.isLeaving = false;
    setIsLeaving(false);
    setIsPastWindow(false);
    setPhase("ended");
    setFinishFailure(failure);
  }

  function trackEndingAction(action: EndingAction) {
    if (!ending) return;
    trackInterview("ending_action", {
      mode: "voice",
      ending: ending.kind,
      action,
    });
  }

  // --- A call that holds the interview -------------------------------------

  // A live call of the person's holds the interview: rejoin it with the
  // ticket this tab kept, or end it.
  function showHeld(
    callId: string,
    then: HeldCall["then"],
    { wentElsewhere = false }: { wentElsewhere?: boolean } = {},
  ) {
    const conn = connRef.current;
    conn.hasChecked = true;
    conn.attempt += 1;
    conn.poll += 1;
    const userId = argsRef.current.userId;
    setHeld({
      callId,
      canRejoin: !!userId && readCallTicket(userId, callId) !== null,
      then,
      wentElsewhere,
    });
    setPhase("held");
  }

  // The server named this call as the one that took the interview: show its
  // ending.
  function showTakenBy(callId: string) {
    const conn = connRef.current;
    conn.hasChecked = true;
    conn.attempt += 1;
    resetView();
    conn.taken = true;
    setPhase("checking");
    void awaitEnding(callId);
  }

  function rejoin() {
    const userId = argsRef.current.userId;
    const kept = held && userId ? readCallTicket(userId, held.callId) : null;
    if (!held) return;
    if (!kept) {
      setHeld({ ...held, canRejoin: false });
      return;
    }
    const context = createCallContext();
    void rejoinCall(context, createCallPlayer(context), kept, held);
  }

  async function rejoinCall(
    context: AudioContext,
    player: HTMLAudioElement,
    kept: CallTicket,
    shown: HeldCall,
  ) {
    const conn = connRef.current;
    const attempt = beginAttempt();
    setPhase("reconnecting");
    // Where to rejoin is the server's word, read now: the relay's socket, and
    // the project the call's room is on. The call may also have ended
    // meanwhile.
    const read = await readStatus(kept.callId);
    if (attempt !== conn.attempt) {
      releasePlayer(player);
      closeContext(context);
      return;
    }
    const call =
      read !== null &&
      read !== "missing" &&
      (read.status === "connecting" || read.status === "live")
        ? read
        : null;
    const relayUrl = call ? relayUrlOf(call) : null;
    if (!call || !relayUrl) {
      releasePlayer(player);
      closeContext(context);
      if (read === null) {
        setPhase("held");
        return;
      }
      setHeld(null);
      setPhase("wrapping_up");
      void awaitEnding(kept.callId);
      return;
    }
    // The call's audio is in its room: it cannot be rejoined from here
    // without the room and this tab's token for it.
    const room = rejoinPassOf(call, kept.roomToken);
    if (!room) {
      releasePlayer(player);
      closeContext(context);
      setHeld({ ...shown, canRejoin: false });
      setPhase("held");
      return;
    }
    let microphone: MediaStream;
    try {
      microphone = await openMicrophone();
    } catch (error) {
      releasePlayer(player);
      closeContext(context);
      if (attempt === conn.attempt) refuseMicrophone(error);
      return;
    }
    if (attempt !== conn.attempt) {
      stopTracks(microphone);
      releasePlayer(player);
      closeContext(context);
      return;
    }
    attachAudio(context, microphone, { isOttoHeard: true });
    const rejoined: OpenCall = {
      callId: kept.callId,
      relayUrl,
      caps: kept.caps,
      ticket: kept.ticket,
      startedAt: kept.startedAt,
      turnsLeft: kept.turnsLeft,
      turns: Math.max(0, kept.caps.max_agent_turns - kept.turnsLeft),
      room,
      marks: null,
      listening: newOttoListening(),
      microphone: microphoneSettingsOf(microphone),
      isLapsed: false,
    };
    conn.call = rejoined;
    conn.shownCallId = kept.callId;
    setNow(Date.now());
    setEndsAt(kept.startedAt + kept.caps.max_call_s * 1000);
    // The socket resumes the call while the browser gets back into its room.
    openDropWindow(rejoined);
    openSocket({ type: "resume", ticket: kept.ticket });
    const isInRoom = await callRoom.enterRoom(
      rejoined,
      room,
      microphone,
      player,
    );
    if (attempt !== conn.attempt || conn.call !== rejoined) return;
    // The call's audio is in its room: a call that cannot get back into it
    // cannot be rejoined from here.
    if (!isInRoom) {
      dropCall();
      setHeld(shown);
      setPhase("held");
    }
  }

  function endHeldCall() {
    if (!held) return;
    // A new call follows from this click, which is the gesture its audio
    // needs.
    const context = held.then === "call" ? createCallContext() : null;
    const player = context ? createCallPlayer(context) : null;
    void endHeldCallThen(held, context, player);
  }

  async function endHeldCallThen(
    current: HeldCall,
    context: AudioContext | null,
    player: HTMLAudioElement | null,
  ) {
    const conn = connRef.current;
    const attempt = ++conn.attempt;
    setPhase("ending_call");
    await endCall(current.callId);
    if (attempt !== conn.attempt) {
      if (player) releasePlayer(player);
      if (context) closeContext(context);
      return;
    }
    const userId = argsRef.current.userId;
    if (userId && readCallTicket(userId, current.callId)) forgetTicket();
    setHeld(null);
    if (current.then === "call" && context && player) {
      keptEndingRef.current = null;
      // Timed from here: ending the held call is no part of this one's start.
      void startCall(context, player, Date.now());
      return;
    }
    if (current.then === "type") {
      setPhase("idle");
      argsRef.current.onTypeInstead({ remember: false });
      return;
    }
    setPhase("wrapping_up");
    void awaitEnding(current.callId);
  }

  // --- Plumbing -------------------------------------------------------------

  function beginAttempt() {
    const conn = connRef.current;
    conn.attempt += 1;
    conn.poll += 1;
    conn.taken = false;
    conn.isNewTurn = true;
    conn.isHangingUp = false;
    conn.lostCall = null;
    resetView();
    return conn.attempt;
  }

  function resetView() {
    setCaptions([]);
    setEndsAt(null);
    setResumedAt(null);
    callRoom.clearReconnecting();
    setIsWrappingUp(false);
    setIsHalfDuplex(false);
    setIsPastWindow(false);
    setIsHangingUp(false);
    setStartFailure(null);
    setEnding(null);
    setEndReason(null);
    setCallStatus(null);
    setDetails(null);
    setDetailsReadAt(null);
    setConfirmedProfile(null);
    setCorrectionsLeft(0);
    editsRef.current = null;
    confirmedRef.current = false;
    setHasEdits(false);
    setIsFreshEnding(false);
    setFinishFailure(null);
    setLevels(null);
    setIsHearing(false);
  }

  // Lets the page's own call go without telling the relay anything: a call
  // ended elsewhere, or about to be.
  function dropCall() {
    const conn = connRef.current;
    conn.call = null;
    conn.isReady = false;
    conn.isHangingUp = false;
    conn.dropDeadline = null;
    clearTimers(conn);
    closeSocket(conn);
    callRoom.leave();
    conn.audio?.close();
    conn.audio = null;
    setLevels(null);
  }

  // The microphone stops now; Otto's last words play out in the room.
  function finishAudio() {
    const conn = connRef.current;
    conn.audio?.close();
    conn.audio = null;
    setLevels(null);
  }

  function keepTicket(call: OpenCall) {
    const userId = argsRef.current.userId;
    if (!userId || !call.ticket || call.startedAt === null) return;
    saveCallTicket(userId, {
      callId: call.callId,
      ticket: call.ticket,
      caps: call.caps,
      startedAt: call.startedAt,
      turnsLeft: call.turnsLeft,
      roomToken: call.room.token,
    });
  }

  function forgetTicket() {
    const userId = argsRef.current.userId;
    if (userId) forgetCallTicket(userId);
  }

  const isBusy = !SETTLED_PHASES.has(phase);
  const isOver = phase === "ended" && ending?.kind === "team";

  return {
    phase,
    captions,
    timeLeft: endsAt !== null ? timeLeftCopy(endsAt - now) : null,
    isWrappingUp,
    // Otto's voice reaches the microphone, so the relay stops listening while
    // he speaks, for the rest of the call.
    isHalfDuplex,
    isPastWindow,
    wasResumed:
      phase === "live" &&
      resumedAt !== null &&
      now - resumedAt < RESUMED_NOTICE_MS,
    isAudioReconnecting: callRoom.isAudioReconnecting,
    isHangingUp,
    isSwitchingToTyping,
    // The person is heard on a live call: their microphone carries sound
    // while Otto is quiet.
    isHearing: phase === "live" && isHearing,
    startFailure: startFailure ?? (isVoiceSpent ? VOICE_SPENT : null),
    // The person's voice time is used up: no way on offers another call.
    isVoiceSpent,
    // A call in this page heard the person, or the ending on screen says the
    // call's words reached the server.
    hasAnswered: wasHeard || ending?.kind === "insufficient",
    ending,
    endReason,
    callStatus,
    details,
    detailsReadAt,
    confirmedProfile,
    correctionsLeft,
    finishFailure,
    isLeaving,
    isFreshEnding,
    canLeaveWithoutChanges: hasEdits && finishFailure !== null,
    leaveWithoutChanges,
    held,
    levels,
    // A call is under way or its words have no answer yet: the step keeps
    // its Skip and Back out of the way.
    isBusy,
    // The call took the interview.
    isOver,
    talk,
    chooseTalk,
    chooseTyping,
    // The microphone check before a call: where it is, how loud the
    // microphone is, and the ways on from it.
    micCheck: {
      status: micCheck.status,
      level: micCheck.level,
      tryAgain: micCheck.open,
      cancel: micCheck.cancel,
    },
    rejoin,
    endHeldCall,
    hangUp,
    typeInstead,
    callAgain,
    openStartOver,
    startOverByCall,
    startOverByTyping,
    startOverFailure,
    shownCallId,
    clearEnding,
    refuseStartOverByTyping,
    skip,
    meetTeam,
    retryFinish,
    showHeld,
    showTakenBy,
  };
}

export type VoiceCallState = ReturnType<typeof useVoiceCall>;

interface StartOverFrom {
  from: "call" | "typed";
  id: string | null;
}

interface KeptEnding {
  ending: CallEnding;
  endReason: string | null;
  callStatus: VoiceCallStatusResponseStatus | null;
  details: InterviewDetails | null;
  detailsReadAt: number | null;
  confirmedProfile: ConfirmedProfile | null;
  correctionsLeft: number;
  isFreshEnding: boolean;
  captions: CaptionLine[];
}

// The relay socket the server names for a live call, when it is one.
function relayUrlOf(call: VoiceCallStatusResponse) {
  return isRelaySocketUrl(call.relay_url) ? call.relay_url : null;
}
