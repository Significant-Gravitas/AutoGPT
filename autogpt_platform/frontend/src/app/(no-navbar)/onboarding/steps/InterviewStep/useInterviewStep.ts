import { convertChatSessionMessagesToUiMessages } from "@/app/(platform)/copilot/helpers/convertChatSessionToUiMessages";
import { queueFollowUpMessage } from "@/app/(platform)/copilot/helpers/queueFollowUpMessage";
import { useCopilotPendingChips } from "@/app/(platform)/copilot/useCopilotPendingChips";
import { useChatDraftAccess } from "@/app/(platform)/copilot/components/ChatInput/useChatDraft";
import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { useCopilotStream } from "@/app/(platform)/copilot/useCopilotStream";
import {
  finishOnboardingInterview,
  getGetOnboardingInterviewDetailsQueryKey,
  getOnboardingInterview,
  startOnboardingInterview,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import {
  getV2GetSession,
  useGetV2GetSession,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { useIsMobile } from "@/app/(platform)/copilot/useIsMobile";
import { setIntroPath } from "@/services/onboarding/brain-dump-handoff";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { useQueryClient } from "@tanstack/react-query";
import type { UIDataTypes, UIMessage, UITools } from "ai";
import { useReducedMotion } from "framer-motion";
import { useEffect, useMemo, useRef, useState } from "react";
import { useOnboardingWizardStore } from "../../store";
import { trackInterview } from "../../tracking";
import { recordSkippedTake } from "../BrainDumpStep/useBrainDumpStep";
import { useMicrophonePermission } from "../BrainDumpStep/useMicrophonePermission";
import { forgetShownPlan } from "../SubscriptionStep/components/PlanPanel/helpers";
import {
  CALLS_SPENT_COPY,
  callProgressOf,
  errorNameOf,
  type MicrophoneRefusal,
  microphoneRefusalOf,
  OPENING_READ_TIMEOUT_MS,
} from "./components/VoiceCall/helpers";
import { rememberInterviewSession } from "@/app/(platform)/copilot/components/ChatMessagesContainer/InterviewSurfaceContext";
import { prepareCallRoom } from "./components/VoiceCall/callRoom";
import { useVoiceCall } from "./components/VoiceCall/useVoiceCall";
import {
  answeredTurns,
  useInterviewDetails,
} from "./components/Endings/useInterviewDetails";
import {
  type EndingArm,
  endsInPanel,
  panelStateOf,
  finishBodyOf,
  type ProfileEdits,
  screenEndingOf,
  typedStartBody,
} from "./components/Endings/helpers";
import {
  FINISH_RETRY_MS,
  FINISH_WAIT_MS,
  finishFailureOf,
  finishPathOf,
  forgetTyping,
  type HeldBy,
  hasAnswered,
  isEndedStage,
  isInterviewClosedError,
  isTypingRemembered,
  OPENING_MESSAGES,
  refusalOf,
  refusedMessageOf,
  rememberTyping,
  RESEND_WAIT_MS,
  resendWaitMs,
  STAGE_READ_INTERVAL_MS,
  STAGE_READ_WINDOW_MS,
  type StartFailure,
  startFailureCopy,
  startFailureOf,
  turnRefusalOf,
  withoutKickoff,
} from "./helpers";

type UiMessages = UIMessage<unknown, UIDataTypes, UITools>[];

const HANDED_OFF_STAGE = "handed_off";

// One draft for the person's interview, the same before the server has
// answered with its session and after.
const DRAFT_KEY = "onboarding-interview";

// How the interview runs on the step: the choice between a call and typing,
// the call, or the typed chat.
export type InterviewMode = "choose" | "talk" | "type";

export function useInterviewStep() {
  const nextStep = useOnboardingWizardStore((s) => s.nextStep);
  const setStepBusy = useOnboardingWizardStore((s) => s.setStepBusy);
  const setStepBack = useOnboardingWizardStore((s) => s.setStepBack);
  const queryClient = useQueryClient();
  const userID = useOnboardingWizardStore((s) => s.userID);
  const voiceFlag = useFlagStatus(Flag.ONBOARDING_INTERVIEW_VOICE);
  const microphone = useMicrophonePermission();
  // While the typed interview runs, a narrow screen shows the coverage meter
  // and a wide one the profile panel; both end on the profile card.
  const isNarrow = useIsMobile();
  const screenEnding = screenEndingOf(isNarrow);
  const reduceMotion = useReducedMotion();

  // What the person, or a server's answer, put on the step: the typed chat
  // or the call. Until then the opening below decides.
  const [surface, setSurface] = useState<"type" | "voice" | null>(null);
  // The server said this deployment cannot offer the person a call.
  const [isVoiceUnavailable, setIsVoiceUnavailable] = useState(false);
  const [micRefusal, setMicRefusal] = useState<MicrophoneRefusal | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [startFailure, setStartFailure] = useState<StartFailure | null>(null);
  const [startedStage, setStartedStage] = useState<string | null>(null);
  // The typed interview had never been opened when the step was, so it opens
  // on Otto's question, and the chat can show that before the server answers.
  const [isUnopened, setIsUnopened] = useState(false);
  const draft = useChatDraftAccess(DRAFT_KEY);
  const [readStage, setReadStage] = useState<string | null>(null);
  const [hasAskedToFinish, setHasAskedToFinish] = useState(false);
  const [hasTriedToFinish, setHasTriedToFinish] = useState(false);
  const [isLeaving, setIsLeaving] = useState(false);
  const [finishFailure, setFinishFailure] = useState<StartFailure | null>(null);
  // The last finish carried the profile card's edits, so a failure of it can
  // go on without them.
  const [hasEdits, setHasEdits] = useState(false);
  // The interview was open in this page session, so the card it closes on
  // is still the person's to put right; one the step opened on closed shows
  // settled.
  const [wasOpenHere, setWasOpenHere] = useState(false);
  const isLeavingRef = useRef(false);
  const handledRefusalRef = useRef<Error | undefined>(undefined);
  const startedRef = useRef(false);
  const startAttemptRef = useRef(0);
  // The screen's ending the server last took from a start.
  const sentScreenRef = useRef<EndingArm | null>(null);
  const turnRanRef = useRef(false);
  // A start sent again for a new screen ending is on its way; the next one
  // waits for it, so the server hears the endings in order.
  const isResendingRef = useRef(false);
  const [, setResends] = useState(0);
  // After a start sent again failed: when it may be tried again, and the
  // timer that tries it then.
  const resendNotBeforeRef = useRef(0);
  const resendTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // A fresh interview asked for from an ending, waiting on the server; and
  // why one was refused, shown under the ending it left in place.
  const [isStartingOver, setIsStartingOver] = useState(false);
  const [startOverFailure, setStartOverFailure] = useState<string | null>(null);

  // With the voice flag on, the step opens on the person's latest call,
  // read before anything typed (useVoiceCall); with no call to pick up, the
  // microphone and a choice to type made earlier in this tab decide.
  const opening = !voiceFlag.ready
    ? null
    : voiceFlag.enabled
      ? "voice"
      : "type";
  const shown = surface ?? opening;

  const voice = useVoiceCall({
    userId: userID,
    isOffered: shown === "voice" && voiceFlag.enabled,
    onTypeInstead: openTyped,
    onLeave: (path) => leaveToTeam(path, "voice"),
    onSkip: skip,
    onCallStarted: startedACall,
    onMicrophoneRefused: refuseMicrophone,
    onNoCall: openWithoutCall,
    onStartOverRefused: refuseStartOverByCall,
    onVoiceOff: () => setIsVoiceUnavailable(true),
  });

  const sessionQuery = useGetV2GetSession(sessionId ?? "", undefined, {
    query: {
      enabled: !!sessionId,
      staleTime: Infinity,
      refetchOnWindowFocus: false,
      refetchOnMount: true,
    },
  });
  const session =
    sessionQuery.data?.status === 200 ? sessionQuery.data.data : null;
  const isSessionReadFailed =
    !!sessionId &&
    (sessionQuery.isError ||
      (!!sessionQuery.data && sessionQuery.data.status !== 200));
  const hasActiveStream = !!session?.active_stream;
  const sessionTenantScope = session
    ? {
        organizationId: session.organization_id ?? null,
        teamId: session.team_id ?? null,
      }
    : undefined;

  // A memo, as in the copilot's useChatSession: useCopilotStream's effects
  // depend on this array, and useHydrateOnStreamEnd compares it by reference
  // to tell a fresh refetch from the snapshot it saw when the stream ended.
  const hydratedMessages = useMemo<UiMessages | undefined>(() => {
    if (!session || !sessionId) return undefined;
    return convertChatSessionMessagesToUiMessages(
      sessionId,
      session.messages ?? [],
      { isComplete: !hasActiveStream },
    ).messages as UiMessages;
  }, [session, sessionId, hasActiveStream]);

  const {
    messages,
    setMessages,
    sendMessage,
    stop,
    status,
    error,
    isReconnecting,
    isFinishProbing,
  } = useCopilotStream({
    userId: userID,
    sessionId,
    sessionTenantScope,
    hydratedMessages,
    hasActiveStream,
    refetchSession: sessionQuery.refetch,
    copilotModel: undefined,
  });

  const { queuedMessages, queueMessage } = useCopilotPendingChips({
    sessionTenantScope,
    sessionId,
    status,
    messages,
    setMessages,
  });

  const isTurnRunning = status === "streaming" || status === "submitted";
  // Otto's reply may close the interview and hand it off, so Skip waits for
  // it; Stop stays offered meanwhile, and a stopped reply brings Skip back.
  const isReplying = shown === "type" && status === "streaming";
  const turns = answeredTurns(withoutKickoff(messages));
  const detailsQuery = useInterviewDetails({
    sessionId,
    turns,
    isTurnRunning,
  });
  // A typed turn refused because a call holds the interview: shown as that
  // call, never as an error on the chat.
  const turnRefusal = turnRefusalOf(error);
  // The server holds the typed interview closed, which "I'm done" alone
  // never does.
  const isTypedClosed =
    isEndedStage(startedStage) ||
    isEndedStage(session?.metadata?.onboarding_interview_stage) ||
    isEndedStage(readStage) ||
    (isInterviewClosedError(error) && !turnRefusal);
  const isTypedOver = hasAskedToFinish || isTypedClosed;
  // Either mode's interview is over: the typed one closed, or a call took
  // it.
  const isOver = shown === "voice" ? voice.isOver : isTypedOver;
  if (session && !isTypedOver && !wasOpenHere) setWasOpenHere(true);
  // The person pressed "I'm done" on the interview open in this tab.
  const endedByPersonRef = useRef(false);

  // The typed interview open in this tab is seen over, once per interview.
  useEffect(() => {
    if (!sessionId || !wasOpenHere || !isTypedOver) return;
    trackInterview(
      "interview_ended",
      {
        mode: "text",
        reason: endedByPersonRef.current ? "user_done" : "closed",
        turns,
      },
      { oncePerTabKey: `interview_ended_text_${sessionId}` },
    );
  }, [sessionId, wasOpenHere, isTypedOver, turns]);

  // On its way from a call to an interview never opened, the typed chat shows
  // while the call ends: all it holds is Otto's question.
  const isTypedShowing =
    shown === "type" || (voice.isSwitchingToTyping && isUnopened && !sessionId);
  const isOpening =
    isTypedShowing &&
    isUnopened &&
    !startFailure &&
    !session &&
    !isSessionReadFailed;

  const mode: InterviewMode | null =
    shown === null
      ? null
      : isTypedShowing
        ? "type"
        : voice.phase === "idle" || voice.phase === "checking"
          ? "choose"
          : "talk";

  // Leaving, a call in flight, or a call's finish on its way: Back stays
  // out of the way.
  const isStepBusy = isLeaving || voice.isBusy || voice.isLeaving;
  useEffect(() => {
    setStepBusy(isStepBusy);
    return () => setStepBusy(false);
  }, [isStepBusy, setStepBusy]);

  const canOfferCall =
    voiceFlag.enabled &&
    !isVoiceUnavailable &&
    !voice.isVoiceSpent &&
    micRefusal === null &&
    microphone.state !== "denied";

  // Back from the typed chat puts the choice between a call and typing on
  // the step again, while a call can still be offered. The typed interview
  // is kept: typing again opens it with its messages.
  const canChooseAgain =
    mode === "type" && canOfferCall && !isTypedOver && !isLeaving;
  useEffect(() => {
    if (!canChooseAgain) return;
    setStepBack(() => {
      forgetTyping(userID);
      setStartFailure(null);
      setSurface("voice");
    });
    return () => setStepBack(null);
  }, [canChooseAgain, setStepBack, userID]);

  // Otto's end signal closes the interview inside the turn; the reply cap and
  // the scope guard close it just after. So once a turn ends the stage is read
  // for a while.
  useEffect(() => {
    if (isTurnRunning) {
      turnRanRef.current = true;
      return;
    }
    if (!turnRanRef.current || !sessionId) return;
    turnRanRef.current = false;
    let cancelled = false;
    async function readUntilOver(id: string) {
      const deadline = Date.now() + STAGE_READ_WINDOW_MS;
      while (!cancelled && Date.now() < deadline) {
        const stage = await fetchStage(id);
        if (cancelled) return;
        if (isEndedStage(stage)) {
          setReadStage(stage);
          return;
        }
        await pause(STAGE_READ_INTERVAL_MS);
      }
    }
    void readUntilOver(sessionId);
    return () => {
      cancelled = true;
    };
  }, [isTurnRunning, sessionId]);

  // A retry, or the typed interview opening again: what failed before is
  // cleared first.
  async function start() {
    setStartFailure(null);
    await openInterview();
  }

  // Every typed start says which ending the screen shows; the server has
  // taken it only once the start answers.
  async function typedStart(startOverFrom: string | null) {
    const sent = screenEnding;
    const response = await startOnboardingInterview(
      typedStartBody(sent, startOverFrom),
    );
    if (response.status === 200) sentScreenRef.current = sent;
    return response;
  }

  // A start answered with an interview that is open, once per interview.
  function reportTypedStart(id: string, stage: string | null | undefined) {
    if (isEndedStage(stage)) return;
    trackInterview(
      "interview_started",
      { mode: "text" },
      { oncePerTabKey: `interview_started_text_${id}` },
    );
  }

  function reportTypedStartFailed(failure: StartFailure) {
    trackInterview("interview_start_failed", {
      mode: "text",
      kind: failure.kind,
    });
  }

  async function openInterview() {
    const attempt = ++startAttemptRef.current;
    try {
      const response = await typedStart(null);
      if (attempt !== startAttemptRef.current) return;
      if (response.status !== 200) {
        reportTypedStartFailed({ kind: "failed" });
        setStartFailure({ kind: "failed" });
        return;
      }
      reportTypedStart(response.data.session_id, response.data.stage);
      setStartedStage(response.data.stage ?? null);
      rememberInterviewSession(response.data.session_id);
      setSessionId(response.data.session_id);
    } catch (startError) {
      if (attempt !== startAttemptRef.current) return;
      const heldBy = refusalOf(startError).heldBy;
      if (heldBy?.callId) {
        showCallThatHolds(heldBy);
        return;
      }
      const failure = startFailureOf(startError);
      reportTypedStartFailed(failure);
      setStartFailure(failure);
    }
  }

  // A voice call holds the interview: rejoin or end the live one, or show
  // how the one that took the interview ended.
  function showCallThatHolds(heldBy: HeldBy) {
    if (!heldBy.callId) return;
    setSurface("voice");
    if (heldBy.kind === "call_in_progress") {
      voice.showHeld(heldBy.callId, "type");
    } else {
      voice.showTakenBy(heldBy.callId);
    }
  }

  // No call to pick up. Before the choice and its Skip can show, the typed
  // interview is read: one already over opens as its transcript with "Meet
  // your team", since a Skip would record a take over it. A deployment that
  // cannot offer a call, a refused microphone, or a choice to type made
  // earlier in this tab, opens the typed interview too; otherwise the
  // choice. The permission is read now, not from the last render.
  async function openWithoutCall() {
    const [typed, permission] = await Promise.all([
      readTypedInterview(),
      microphone.refresh(),
    ]);
    if (typed?.voice_available === false) setIsVoiceUnavailable(true);
    setIsUnopened(!!typed && !typed.session_id);
    if (
      typed?.is_over ||
      typed?.voice_available === false ||
      permission === "denied" ||
      isTypingRemembered(userID)
    ) {
      openTyped({ remember: false });
      return;
    }
    // The choice shows: a call's room is warmed before the person asks.
    if (typed?.voice_available && typed.livekit_url) {
      void prepareCallRoom(typed.livekit_url);
    }
  }

  // Puts the typed interview on the step, opening it again when a call held
  // it before; a start-over opens a fresh one in place of the interview that
  // is over.
  function openTyped({
    remember,
    isStartOver = false,
  }: {
    remember: boolean;
    isStartOver?: boolean;
  }) {
    if (isStartOver) {
      void startOverTyped();
      return;
    }
    if (remember) rememberTyping(userID);
    setSurface("type");
    if (startedRef.current) void start();
  }

  // A fresh typed interview in place of the one the ending on screen shows,
  // the typed one's or a call's. What is on screen stays until the server
  // opens the new one; a refusal leaves it there, with why.
  async function startOverTyped() {
    const fromCall = shown === "voice";
    const setAside = fromCall ? voice.shownCallId() : sessionId;
    const attempt = ++startAttemptRef.current;
    setIsStartingOver(true);
    setStartOverFailure(null);
    try {
      const response = await typedStart(setAside);
      if (attempt !== startAttemptRef.current) return;
      if (response.status !== 200) {
        reportTypedStartFailed({ kind: "failed" });
        refuseStartOver(startFailureCopy({ kind: "failed" }), fromCall);
        return;
      }
      reportTypedStart(response.data.session_id, response.data.stage);
      clearTypedInterview();
      if (fromCall) voice.clearEnding();
      rememberTyping(userID);
      startedRef.current = true;
      setStartFailure(null);
      setSurface("type");
      setStartedStage(response.data.stage ?? null);
      rememberInterviewSession(response.data.session_id);
      setSessionId(response.data.session_id);
    } catch (startError) {
      if (attempt !== startAttemptRef.current) return;
      const heldBy = refusalOf(startError).heldBy;
      if (heldBy?.callId) {
        showCallThatHolds(heldBy);
        return;
      }
      const failure = startFailureOf(startError);
      reportTypedStartFailed(failure);
      refuseStartOver(startFailureCopy(failure), fromCall);
    } finally {
      setIsStartingOver(false);
    }
  }

  function refuseStartOver(message: string, fromCall: boolean) {
    if (fromCall) {
      voice.refuseStartOverByTyping(message);
      return;
    }
    setStartOverFailure(message);
  }

  // A call asked for from the typed interview's ending was refused: that
  // ending shows again, as it was.
  function refuseStartOverByCall(message: string | null) {
    setSurface("type");
    setStartOverFailure(message);
  }

  // The server takes a call after a typed interview that is over only by
  // setting that one aside: typing from the call opens a fresh one.
  function startedACall() {
    forgetTyping(userID);
    if (isTypedOver) clearTypedInterview();
  }

  // What the next typed start opens is a fresh interview.
  function clearTypedInterview() {
    endedByPersonRef.current = false;
    setIsUnopened(true);
    draft.write("");
    setSessionId(null);
    setStartedStage(null);
    setReadStage(null);
    setHasAskedToFinish(false);
    setHasTriedToFinish(false);
    setFinishFailure(null);
  }

  function trackTypedEndingAction(action: string) {
    trackInterview("ending_action", { mode: "text", ending: "team", action });
  }

  // From the typed interview's ending: a fresh interview, typed or by call.
  function startOverByTyping() {
    if (isLeavingRef.current) return;
    trackTypedEndingAction("type_instead");
    openTyped({ remember: true, isStartOver: true });
  }

  function startOverByCall() {
    if (isLeavingRef.current) return;
    trackTypedEndingAction("call_again");
    setStartOverFailure(null);
    setSurface("voice");
    voice.startOverByCall(sessionId);
  }

  function refuseMicrophone(refusal: MicrophoneRefusal) {
    setMicRefusal(refusal);
    openTyped({ remember: false });
    // A dismissed prompt fires no change event, so the state is read again
    // for the notice to say which refusal it was.
    void microphone.refresh();
  }

  // After a refused microphone: ask the browser again, and offer the call
  // once it says yes.
  async function retryMicrophone() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: true,
      });
      stream.getTracks().forEach((track) => track.stop());
    } catch (micError) {
      trackInterview("voice_interview_mic_failed", {
        error_name: errorNameOf(micError),
      });
      setMicRefusal(microphoneRefusalOf(micError));
      await microphone.refresh();
      return;
    }
    setMicRefusal(null);
    forgetTyping(userID);
    setSurface("voice");
    await microphone.refresh();
  }

  // "I'm done": the typed interview reads as over here, so its ending shows
  // as it does for one Otto closed. The server hears nothing until the
  // person goes on from that ending.
  function askToFinish() {
    if (isLeavingRef.current || isTypedOver) return;
    endedByPersonRef.current = true;
    setHasAskedToFinish(true);
  }

  // Back into the interview "I'm done" ended here. The server still holds
  // it open, so the conversation goes on where it stopped.
  function keepGoing() {
    if (isLeavingRef.current) return;
    trackTypedEndingAction("keep_going");
    endedByPersonRef.current = false;
    setHasAskedToFinish(false);
  }

  // The person goes on from the interview's ending, with the profile card's
  // edits when there are any; the server closes the interview, if it is
  // still open, and hands it off. A correction the server cannot take yet
  // (409: the take is still being built) is waited out and asked again, for
  // a while.
  async function finish(
    edits: ProfileEdits | null = null,
    { isConfirmed = false }: { isConfirmed?: boolean } = {},
  ) {
    if (isLeavingRef.current) return;
    isLeavingRef.current = true;
    setIsLeaving(true);
    setHasAskedToFinish(true);
    setHasTriedToFinish(true);
    setHasEdits(!!edits);
    setFinishFailure(null);
    let path: "A" | "B" | null = null;
    let failure: StartFailure | null = null;
    const waitEndsAt = Date.now() + FINISH_WAIT_MS;
    for (;;) {
      try {
        const response = await finishOnboardingInterview(
          finishBodyOf(edits, isConfirmed),
        );
        path = response.status === 200 ? finishPathOf(response.data) : null;
        break;
      } catch (finishError) {
        // Refused because a voice call holds the interview: the call shows,
        // as it does for the typed start.
        const refusal = refusalOf(finishError);
        if (refusal.heldBy?.callId) {
          isLeavingRef.current = false;
          setIsLeaving(false);
          showCallThatHolds(refusal.heldBy);
          return;
        }
        if (refusal.status !== 409 || Date.now() >= waitEndsAt) {
          failure = finishFailureOf(finishError);
          break;
        }
      }
      await pause(FINISH_RETRY_MS);
    }
    if (path === null) {
      const gaveUp = failure ?? { kind: "failed" };
      trackInterview("interview_finish_failed", {
        mode: "text",
        kind: gaveUp.kind,
      });
      isLeavingRef.current = false;
      setIsLeaving(false);
      setFinishFailure(gaveUp);
      return;
    }
    // Back on this step reads what was confirmed, and what is left to put
    // right, again.
    void queryClient.invalidateQueries({
      queryKey: getGetOnboardingInterviewDetailsQueryKey(),
      refetchType: "none",
    });
    await leaveToTeam(path, "text");
  }

  // The edits could not be saved: the person goes on without them.
  async function leaveWithoutChanges() {
    trackTypedEndingAction("without_changes");
    await finish(null);
  }

  // Both modes leave the step the same way, on the path the hand-off's
  // answer decided.
  async function leaveToTeam(path: "A" | "B", leftFrom: "text" | "voice") {
    isLeavingRef.current = true;
    setIsLeaving(true);
    setIntroPath(path);
    forgetShownPlan(useOnboardingWizardStore.getState().userID);
    trackInterview("team_screen_reached", { mode: leftFrom, path });
    await saveWizardAnswers();
    nextStep();
  }

  async function skip() {
    if (isOver || isStepBusy || isReplying || isLeavingRef.current) return;
    trackInterview("interview_skipped", {
      mode: shown === "voice" ? "voice" : "text",
      from:
        shown === "voice" && voice.phase === "ended"
          ? "ending"
          : mode === "type"
            ? "typed"
            : "choice",
      answered: hasAnswered(messages) || voice.hasAnswered,
    });
    isLeavingRef.current = true;
    setIsLeaving(true);
    setIntroPath("B");
    forgetShownPlan(useOnboardingWizardStore.getState().userID);
    await saveWizardAnswers();
    nextStep();
    await recordSkippedTake();
  }

  // The server never took the refused message: it leaves the chat, and its
  // text waits in the composer for when the person types again.
  function takeBackRefusedMessage() {
    const refused = refusedMessageOf(messages);
    if (!refused) return;
    setMessages(messages.filter((message) => message.id !== refused.id));
    if (refused.text) {
      useCopilotUIStore.getState().setInitialPrompt(refused.text);
    }
  }

  // Before the person's first message after a call, the call's words can
  // still land and take the interview; the turn refused for it shows that
  // call's ending, as the typed start's refusal does.
  useEffect(() => {
    if (!turnRefusal || handledRefusalRef.current === error) return;
    handledRefusalRef.current = error;
    takeBackRefusedMessage();
    showCallThatHolds(turnRefusal);
  });

  // The typed interview opens once it is on the step, with nothing failed
  // yet to clear; a retry calls start itself.
  useEffect(() => {
    if (shown !== "type" || startedRef.current) return;
    startedRef.current = true;
    void openInterview();
  });

  async function onSend(message: string) {
    const trimmed = message.trim();
    if (!trimmed || !sessionId || isOver) return;
    if (isTurnRunning) {
      try {
        await queueFollowUpMessage(sessionId, trimmed, sessionTenantScope);
        queueMessage(trimmed);
      } catch (queueError) {
        // The turn ended while the message was on its way: send it instead.
        if (
          queueError instanceof Error &&
          queueError.name === "QueueFollowUpNotActiveError"
        ) {
          sendMessage({ text: trimmed });
          return;
        }
        throw queueError;
      }
      return;
    }
    sendMessage({ text: trimmed });
  }

  // The screen crossed from narrow to wide or back during the interview:
  // the server hears the new ending through the start, which adopts the
  // same interview. Only once Otto's greeting is written, so the start
  // finds the interview under way and starts, charges and refuses nothing.
  const hasGreeting = withoutKickoff(messages).some(
    (message) => message.role === "assistant",
  );
  useEffect(() => {
    if (!sessionId || isTypedOver || !hasGreeting) return;
    if (sentScreenRef.current === null || isResendingRef.current) return;
    if (sentScreenRef.current === screenEnding) return;
    if (Date.now() < resendNotBeforeRef.current) return;
    isResendingRef.current = true;
    void typedStart(null)
      .then((response) => (response.status === 200 ? null : RESEND_WAIT_MS))
      .catch((failure: unknown) => resendWaitMs(failure))
      .then((waitMs) => {
        isResendingRef.current = false;
        // Taken: the screen may have crossed again meanwhile.
        if (waitMs === null) {
          setResends((count) => count + 1);
          return;
        }
        // Not taken: once more after the server's wait, whatever else
        // renders the step meanwhile.
        resendNotBeforeRef.current = Date.now() + waitMs;
        resendTimerRef.current = setTimeout(
          () => setResends((count) => count + 1),
          waitMs,
        );
      });
  });
  useEffect(() => {
    if (isTypedOver) clearResendTimer();
    return clearResendTimer;
  }, [isTypedOver]);

  function clearResendTimer() {
    if (resendTimerRef.current === null) return;
    clearTimeout(resendTimerRef.current);
    resendTimerRef.current = null;
  }

  // Until a read of the interview that is over has answered, its ending
  // waits: nothing offers the way on without what was heard. A session that
  // cannot be read leaves nothing to read.
  const hasNothingToRead =
    (!!session || isSessionReadFailed) &&
    turns === 0 &&
    answeredTurns(withoutKickoff(hydratedMessages ?? [])) === 0;
  const isDetailsPending =
    isTypedOver &&
    !hasNothingToRead &&
    !detailsQuery.hasRead &&
    !detailsQuery.isFailed;

  const typedMessages = withoutKickoff(messages);

  const details = detailsQuery.data;
  const isTypedSettled =
    isTypedOver &&
    [
      startedStage,
      readStage,
      session?.metadata?.onboarding_interview_stage,
    ].includes(HANDED_OFF_STAGE);

  // Opened on an interview handed off before: its profile can be put right
  // while corrections are left, and is read-only after.
  const isTypedEndingSettled =
    isTypedSettled && !wasOpenHere && detailsQuery.correctionsLeft === 0;
  const confirmed = isTypedSettled ? detailsQuery.confirmed : null;
  const panelState = panelStateOf(
    isTypedOver,
    isTypedEndingSettled,
    details,
    isDetailsPending,
    confirmed,
  );
  // The panel sits beside the chat on a wide screen from the first message.
  // A narrow screen shows it above the chat only once the ending is in it,
  // so it keeps its place in the tree as the screen crosses the breakpoint
  // with an edit in progress.
  const isEndingInPanel = endsInPanel(panelState);
  const isPanel = !isNarrow || isEndingInPanel;

  // The typed interview's ending shows for one open in this tab, once its
  // read has answered.
  const isTypedEndingShown =
    shown === "type" && isTypedOver && wasOpenHere && !isDetailsPending;
  useEffect(() => {
    if (!isTypedEndingShown || !sessionId) return;
    trackInterview(
      "ending_shown",
      { mode: "text", ending: "team" },
      { oncePerTabKey: `text_ending_shown_${sessionId}` },
    );
  }, [isTypedEndingShown, sessionId]);

  // The interview ends here on a narrow screen: the page goes up to the
  // profile above the chat.
  const wasEndingInPanelRef = useRef(false);
  useEffect(() => {
    const wasEndingInPanel = wasEndingInPanelRef.current;
    wasEndingInPanelRef.current = isEndingInPanel;
    if (!isEndingInPanel || wasEndingInPanel || !isNarrow || !wasOpenHere) {
      return;
    }
    window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
  }, [isEndingInPanel, isNarrow, wasOpenHere, reduceMotion]);

  // The call's progress sits beside it on a wide screen and is a meter above
  // its buttons on a narrow one. Once the call asks "Is this you?", where it
  // shows is kept, so an edit in progress survives the screen crossing.
  const callProgress = callProgressOf(voice);
  const [isCallPanelKept, setIsCallPanelKept] = useState<boolean | null>(null);
  if (callProgress === "confirm" && isCallPanelKept === null) {
    setIsCallPanelKept(!isNarrow);
  }
  if (callProgress !== "confirm" && isCallPanelKept !== null) {
    setIsCallPanelKept(null);
  }
  const isCallPanel = isCallPanelKept ?? !isNarrow;

  return {
    draftKey: DRAFT_KEY,
    mode,
    isNarrow,
    voice,
    callProgress: {
      panel: isCallPanel ? callProgress : null,
      meter:
        callProgress === "live" && !isCallPanel
          ? (voice.details?.topics ?? [])
          : null,
    },
    meter: isNarrow && !isTypedOver ? (details?.topics ?? []) : null,
    isDetailsPending,
    panel: isPanel
      ? {
          state: panelState,
          details,
          confirmed,
          readAt: detailsQuery.readAt,
        }
      : null,
    typedStartOver: {
      canCall: canOfferCall,
      hasKept: hasAnswered(messages),
      isStartingOver,
      failure: startOverFailure,
      note: voice.isVoiceSpent ? CALLS_SPENT_COPY : null,
      onOpen: () => trackTypedEndingAction("start_over"),
      onCallAgain: startOverByCall,
      onTypeInstead: startOverByTyping,
    },
    isMicBlocked:
      voiceFlag.enabled &&
      !isVoiceUnavailable &&
      (micRefusal === "blocked" || microphone.state === "denied"),
    isMicUnavailable: micRefusal === "unavailable",
    micPermission: microphone.state,
    retryMicrophone,
    sessionId,
    startFailure,
    isOpening,
    // Nothing can be sent before the interview is open.
    isSendHeld: isOpening,
    isChatShowing:
      isTypedShowing && (!!sessionId || isOpening) && !startFailure,
    retryStart: start,
    messages:
      typedMessages.length === 0 && isUnopened && !isTypedOver
        ? OPENING_MESSAGES
        : typedMessages,
    status,
    error: isOver || turnRefusal ? undefined : error,
    stop,
    onSend,
    queuedMessages,
    isHydrating: !!sessionId && !session && !isOpening,
    isTurnSettling: isReconnecting || isFinishProbing || hasActiveStream,
    isTurnRunning,
    isOver,
    // Skip is for an open interview, and keeps out of the way of a call in
    // flight, whose words would land after it.
    canSkip: !isOver && !isStepBusy && !isReplying,
    canFinishEarly: hasAnswered(messages) && !isTurnRunning && !isOver,
    isLeaving,
    finishFailure,
    askToFinish,
    // Offered in place of a start-over while nothing has been sent to close
    // the interview: a start-over would open this same one again.
    keepGoing:
      hasAskedToFinish && !isTypedClosed && !hasTriedToFinish
        ? keepGoing
        : null,
    finish,
    canLeaveWithoutChanges: hasEdits && finishFailure !== null,
    leaveWithoutChanges,
    skip,
  };
}

// The server builds the team from the saved wizard answers, and a change
// reaches it only after a short delay unless flushed.
async function saveWizardAnswers() {
  await useOnboardingWizardStore
    .getState()
    .flushProgress?.()
    .catch(() => undefined);
}

// The typed interview as it stands, read without starting it, with whether
// a call may be offered; null when it cannot be read, which leaves the
// choice to show.
async function readTypedInterview() {
  const giveUp = new AbortController();
  const timer = setTimeout(() => giveUp.abort(), OPENING_READ_TIMEOUT_MS);
  try {
    const response = await getOnboardingInterview({ signal: giveUp.signal });
    return response.status === 200 ? response.data : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function fetchStage(sessionId: string) {
  try {
    const response = await getV2GetSession(sessionId, { limit: 1 });
    if (response.status !== 200) return null;
    return response.data.metadata?.onboarding_interview_stage ?? null;
  } catch {
    return null;
  }
}

function pause(ms: number) {
  return new Promise<void>((resolve) => setTimeout(resolve, ms));
}
