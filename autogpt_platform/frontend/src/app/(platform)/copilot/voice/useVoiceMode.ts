"use client";

import type { UIMessage } from "ai";
import { useEffect, useInsertionEffect, useRef, useState } from "react";

import { useToast } from "@/components/molecules/Toast/use-toast";
import { isMicrophonePermissionDenied } from "@/lib/microphone";
import { trackVoiceMode } from "@/services/copilot/voice-mode-analytics";

import { primeAudioContext } from "./audioContext";
import { playClickSound } from "./clickSound";
import { downloadRecording } from "./downloadRecording";
import {
  describeVoiceState,
  isMicOpen,
  voiceReduce,
  type VoiceEvent,
  type VoiceState,
} from "./micStateMachine";
import { setVoiceTurnActive, takeVoiceStart } from "./pendingVoiceStart";
import { createReplyTextReader } from "./replyText";
import { synthesizeSpeech, transcribeUtterance } from "./speechApi";
import { LATER_CHUNK_MIN_CHARS, takeSpeakableChunks } from "./speechChunker";
import { createSpeechPlayer, type SpeechPlayer } from "./speechPlayer";
import { stripMarkdownForSpeech } from "./stripMarkdownForSpeech";
import { isRejectableTranscript } from "./transcriptFilters";
import { startVadSession, type VadSession } from "./vadSession";

/** The mic closes after this long without speech. */
export const SILENCE_TIMEOUT_MS = 8_000;
/** A session that never completes a turn — a noisy room — closes anyway. */
const MAX_SESSION_MS = 5 * 60 * 1000;
/**
 * Nothing at all from the turn for this long — no text, no tool activity —
 * and the mic goes back. Reset on every sign of life: a tool chain routinely
 * runs longer than this, and giving up mid-turn strands the reply unspoken.
 */
const REPLY_SILENCE_MS = 90_000;
/**
 * A sentence at the very end of the buffer is held back in case the next
 * delta turns "3." into "3.5". If no more text arrives for this long the
 * turn has moved on to tool calls, and holding it means silence for as long
 * as the tools take — so say it.
 */
const TEXT_SETTLED_MS = 800;

/** A transcription that failed with its audio still held. */
export interface VoiceFailure {
  message: string;
}

interface Args {
  enabled: boolean;
  messages: UIMessage[];
  isStreaming: boolean;
  /**
   * The socket is closed but the turn is not over: the post-close probe and
   * a scheduled reconnect both read as "not streaming" to the SDK, and
   * handing the mic back there leaves the rest of the turn unspoken.
   */
  isReconnecting?: boolean;
  isFinishProbing?: boolean;
  sessionId: string | null;
  /** The chat's own, which what is spoken counts in: null for the person's. */
  organizationId: string | null;
  silenceTimeoutMs?: number;
  onSend: (message: string) => void | Promise<void>;
}

export function useVoiceMode({
  enabled,
  messages,
  isStreaming,
  isReconnecting = false,
  isFinishProbing = false,
  sessionId,
  organizationId,
  silenceTimeoutMs = SILENCE_TIMEOUT_MS,
  onSend,
}: Args) {
  const isReplyInFlight = isStreaming || isReconnecting || isFinishProbing;
  const [state, setState] = useState<VoiceState>("off");
  const { toast } = useToast();

  const inputs = useRef({
    sessionId,
    organizationId,
    onSend,
    silenceTimeoutMs,
  });
  useInsertionEffect(() => {
    inputs.current = { sessionId, organizationId, onSend, silenceTimeoutMs };
  });

  const stateRef = useRef<VoiceState>("off");
  const playerRef = useRef<SpeechPlayer | null>(null);
  const vadRef = useRef<VadSession | null>(null);
  const timers = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());
  const reader = useRef(createReplyTextReader());
  const chunkBuffer = useRef("");
  const replyDone = useRef(false);
  const spokeThisTurn = useRef(false);
  /** One synthesis failure per turn is news; the next four are noise. */
  const reportedThisTurn = useRef(false);
  const lastMessageId = useRef("");
  const turnIndex = useRef(0);
  /** Speech end, for the two latencies the funnel measures. */
  const utteranceEndedAt = useRef(0);
  /** Speech end to the reply's first sound, sent on `voice_turn_completed`. */
  const firstSoundLatencyMs = useRef<number | null>(null);
  const wasInFlight = useRef(false);
  // Bumped by every activate and deactivate. Work started under an older
  // token belongs to a session the user has already left.
  const activation = useRef(0);
  // A ref as well as state: two clicks in one tick both read the pre-render
  // value, which is exactly the double-click that used to leak a session.
  const starting = useRef(false);
  const [isStarting, setIsStarting] = useState(false);
  // A transcription that failed must not take the audio with it: the user has
  // already spoken, and nothing else on this page can give that back.
  const failedUtterance = useRef<Blob | null>(null);
  const [failure, setFailure] = useState<VoiceFailure | null>(null);
  // deactivate reaches the silence timer through syncMic, so the timer calls
  // it through a ref rather than by name. Every render's deactivate touches
  // only refs and state setters, so the latest one is the same function.
  const latestDeactivate = useRef<
    ((reason: "user" | "silence_timeout") => void) | null
  >(null);

  function clearTimer(name: string) {
    const timer = timers.current.get(name);
    if (timer) {
      clearTimeout(timer);
      timers.current.delete(name);
    }
  }

  function setTimer(name: string, ms: number, run: () => void) {
    clearTimer(name);
    timers.current.set(name, setTimeout(run, ms));
  }

  function clearTimers() {
    timers.current.forEach(clearTimeout);
    timers.current.clear();
  }

  function report(error: unknown) {
    console.error("[Voice mode]", error);
    toast({
      title: "Voice mode",
      description:
        error instanceof Error ? error.message : "Something went wrong.",
      variant: "destructive",
    });
  }

  function setStarting(value: boolean) {
    starting.current = value;
    setIsStarting(value);
  }

  function clearFailure() {
    failedUtterance.current = null;
    setFailure(null);
  }

  function discardReply() {
    chunkBuffer.current = "";
    reader.current.reset();
    replyDone.current = true;
  }

  // A turn cut off before its reply finished never reaches
  // `voice_turn_completed`, and the slow replies are the ones most likely to
  // be cut off, so their first-sound latency goes out on the drop instead.
  function trackInterruptedTurn() {
    if (stateRef.current !== "thinking" && stateRef.current !== "speaking") {
      return;
    }
    trackVoiceMode("voice_turn_dropped", {
      reason: "interrupted",
      turn_index: turnIndex.current,
      first_sound_latency_ms: firstSoundLatencyMs.current,
    });
    firstSoundLatencyMs.current = null;
  }

  function syncMic(next: VoiceState) {
    if (isMicOpen(next)) vadRef.current?.resume();
    else vadRef.current?.pause();

    if (next === "listening" && !failedUtterance.current) {
      setTimer("silence", inputs.current.silenceTimeoutMs, () =>
        latestDeactivate.current?.("silence_timeout"),
      );
    } else {
      clearTimer("silence");
    }
    if (next === "listening" || next === "off") {
      clearTimer("reply");
      clearTimer("textSettled");
    }
  }

  function dispatch(event: VoiceEvent) {
    const next = voiceReduce(stateRef.current, event);
    if (next === stateRef.current) return;
    if (event.type === "REPLY_DONE") {
      trackVoiceMode("voice_turn_completed", {
        turn_index: turnIndex.current,
        first_sound_latency_ms: firstSoundLatencyMs.current,
      });
      firstSoundLatencyMs.current = null;
    }
    stateRef.current = next;
    setState(next);
    syncMic(next);
  }

  function deactivate(reason: "user" | "silence_timeout" = "user") {
    trackInterruptedTurn();
    if (stateRef.current !== "off") {
      trackVoiceMode(
        reason === "silence_timeout"
          ? "voice_mode_timed_out"
          : "voice_mode_stopped",
        { turns: turnIndex.current, state: stateRef.current },
      );
    }
    activation.current += 1;
    setVoiceTurnActive(false);
    setStarting(false);
    clearFailure();
    clearTimers();
    playerRef.current?.stop();
    discardReply();
    void vadRef.current?.destroy();
    vadRef.current = null;
    dispatch({ type: "DISABLE" });
  }

  function player(): SpeechPlayer {
    if (!playerRef.current) {
      playerRef.current = createSpeechPlayer({
        synthesize: (text) =>
          synthesizeSpeech(
            text,
            inputs.current.sessionId,
            inputs.current.organizationId,
          ),
        onIdle: () => {
          if (replyDone.current) dispatch({ type: "REPLY_DONE" });
        },
        onPlaybackStart: () => {
          if (!utteranceEndedAt.current) return;
          firstSoundLatencyMs.current = Date.now() - utteranceEndedAt.current;
          utteranceEndedAt.current = 0;
        },
        onError: (error) => {
          trackVoiceMode("voice_mode_error", { stage: "synthesis" });
          // A reply is one request per sentence, so an outage that refuses
          // the first refuses them all — and the user reads the same red box
          // once per sentence.
          if (reportedThisTurn.current) return;
          reportedThisTurn.current = true;
          report(error);
        },
      });
    }
    return playerRef.current;
  }

  function speak(text: string) {
    const speakable = stripMarkdownForSpeech(text);
    if (!speakable) return;
    spokeThisTurn.current = true;
    player().enqueue(speakable);
    dispatch({ type: "REPLY_SPEAKING" });
  }

  function armReplyWatchdog() {
    setTimer("reply", REPLY_SILENCE_MS, () => {
      replyDone.current = true;
      if (player().isIdle()) dispatch({ type: "REPLY_DONE" });
    });
  }

  /** Speak whatever is pending once the model stops adding to it. */
  function armTextSettledFlush() {
    setTimer("textSettled", TEXT_SETTLED_MS, () => {
      if (!chunkBuffer.current) return;
      const { chunks } = takeSpeakableChunks(chunkBuffer.current, true);
      chunkBuffer.current = "";
      chunks.forEach(speak);
    });
  }

  function startTurn() {
    replyDone.current = false;
    spokeThisTurn.current = false;
    reportedThisTurn.current = false;
    lastMessageId.current = "";
    chunkBuffer.current = "";
    reader.current.reset();
    clearTimer("session");
    dispatch({ type: "TRANSCRIPT_SENT" });
    armReplyWatchdog();
  }

  function consumeReply() {
    if (replyDone.current) return;
    // Any activity at all — a tool part, a status, more text — proves the
    // turn is alive, so the mic is not owed back yet.
    armReplyWatchdog();

    const last = messages[messages.length - 1];
    if (last?.role !== "assistant") return;

    // A message after a tool round is a fresh passage: its first sentence
    // races the clock again rather than waiting behind the prosody minimum.
    if (last.id !== lastMessageId.current) {
      lastMessageId.current = last.id;
      spokeThisTurn.current = false;
      // Whatever the previous message left unspoken — typically the sentence
      // said before a tool call — is still owed, but must not run into the
      // next message's first words.
      if (chunkBuffer.current && !chunkBuffer.current.endsWith("\n")) {
        chunkBuffer.current += "\n";
      }
    }

    const full = last.parts
      .map((part) => (part.type === "text" ? part.text : ""))
      .join("");
    const added = reader.current.read(last.id, full);
    chunkBuffer.current += added;

    // Only the first chunk races the clock; later ones read better long.
    const minChars = spokeThisTurn.current ? LATER_CHUNK_MIN_CHARS : 0;
    const { chunks, rest } = takeSpeakableChunks(
      chunkBuffer.current,
      false,
      minChars,
    );
    chunkBuffer.current = rest;
    chunks.forEach(speak);

    // Only new text restarts the wait; tool parts keep arriving and would
    // otherwise hold the pending sentence back for the whole tool chain.
    if (added) armTextSettledFlush();
  }

  function finishReply() {
    const tail = chunkBuffer.current + reader.current.flush();
    chunkBuffer.current = "";
    takeSpeakableChunks(tail, true).chunks.forEach(speak);

    replyDone.current = true;
    reader.current.reset();
    clearTimer("reply");
    if (player().isIdle()) dispatch({ type: "REPLY_DONE" });
  }

  /** Assumes the state is already `transcribing`. */
  async function transcribeAndSend(wav: Blob) {
    const mine = activation.current;

    let transcript = "";
    try {
      transcript = await transcribeUtterance(wav);
    } catch (error) {
      // A session the user has already left owns none of this: writing the
      // failure back here would resurrect the old recording under the next
      // activation, and re-arm a session timer deactivate had just cleared.
      if (mine !== activation.current || stateRef.current !== "transcribing") {
        return;
      }
      console.error("[Voice mode]", error);
      // No toast: it takes the only retry affordance off screen with it after
      // five seconds, and the audio behind it is unrecoverable once dropped.
      failedUtterance.current = wav;
      setFailure({
        message:
          error instanceof Error && error.message
            ? error.message
            : "Transcription failed",
      });
      // The mic comes back, but its 8-second silence close must not: that
      // would take the recording with it before the user has read the error.
      // The session cap is what ends an abandoned session from here.
      setTimer("session", MAX_SESSION_MS, () => deactivate("silence_timeout"));
      trackVoiceMode("voice_turn_dropped", { reason: "transcribe_failed" });
      dispatch({ type: "TRANSCRIPT_DROPPED" });
      return;
    }
    const transcribeLatencyMs = Date.now() - utteranceEndedAt.current;

    // Transcription takes a second or two. Sending a turn the user opted out
    // of during it is worse than losing the utterance.
    if (mine !== activation.current || stateRef.current !== "transcribing") {
      playerRef.current?.stop();
      return;
    }

    if (isRejectableTranscript(transcript)) {
      playerRef.current?.stop();
      trackVoiceMode("voice_turn_dropped", {
        reason: "filler_or_empty",
        transcribe_latency_ms: transcribeLatencyMs,
      });
      dispatch({ type: "TRANSCRIPT_DROPPED" });
      return;
    }

    startTurn();
    turnIndex.current += 1;
    firstSoundLatencyMs.current = null;
    trackVoiceMode("voice_turn_sent", {
      turn_index: turnIndex.current,
      transcript_chars: transcript.trim().length,
      transcribe_latency_ms: transcribeLatencyMs,
    });
    try {
      await inputs.current.onSend(transcript.trim());
    } catch (error) {
      report(error);
      trackVoiceMode("voice_mode_error", { stage: "send" });
      dispatch({ type: "ERROR" });
    }
  }

  async function handleUtterance(wav: Blob) {
    utteranceEndedAt.current = Date.now();
    dispatch({ type: "SPEECH_END" });
    playClickSound();
    await transcribeAndSend(wav);
  }

  /** Retries the utterance that failed, byte for byte. */
  async function retryFailedUtterance() {
    const wav = failedUtterance.current;
    if (!wav) return;
    dispatch({ type: "RETRY" });
    // Refused — the user is already speaking again, or the session has moved
    // on. The failure stays up, audio and all; dropping it here would lose
    // the recording to a click that did nothing.
    if (stateRef.current !== "transcribing") return;
    clearFailure();
    trackVoiceMode("voice_transcribe_retried", {
      turn_index: turnIndex.current,
    });
    utteranceEndedAt.current = Date.now();
    await transcribeAndSend(wav);
  }

  function downloadFailedUtterance() {
    const wav = failedUtterance.current;
    if (!wav) return;
    trackVoiceMode("voice_recording_downloaded", {
      turn_index: turnIndex.current,
    });
    downloadRecording(wav);
  }

  async function openVadSession(mine: number): Promise<VadSession | null> {
    try {
      return await startVadSession({
        onSpeechStart: () => {
          // A new utterance supersedes the failed one; leaving the old error
          // on screen while the mic is live invites a retry of the wrong audio.
          clearFailure();
          dispatch({ type: "SPEECH_START" });
        },
        onMisfire: () => {
          trackVoiceMode("voice_turn_dropped", { reason: "vad_misfire" });
          dispatch({ type: "SPEECH_MISFIRE" });
        },
        onSpeechEnd: (wav) => void handleUtterance(wav),
      });
    } catch (error) {
      // A start the user already abandoned — left the page, or toggled off —
      // has nobody to tell; a toast here lands on whatever page is showing.
      if (mine !== activation.current) return null;
      report(error);
      trackVoiceMode(
        isMicrophonePermissionDenied(error)
          ? "voice_mode_permission_denied"
          : "voice_mode_error",
        { stage: "vad_start" },
      );
      return null;
    }
  }

  async function activate() {
    const mine = ++activation.current;
    setStarting(true);
    // Unlocking here, inside the click, is what lets later chunks play at all.
    player().unlock();
    primeAudioContext();

    const session = await openVadSession(mine).finally(() => {
      setStarting(false);
    });
    if (!session) return;

    // Model download and getUserMedia take seconds; the user may have left in
    // the meantime. An undestroyed session here keeps the mic live for good.
    if (mine !== activation.current) {
      void session.destroy();
      return;
    }

    vadRef.current = session;
    setVoiceTurnActive(true);
    turnIndex.current = 0;
    trackVoiceMode("voice_mode_started", {
      entry: inputs.current.sessionId ? "existing_chat" : "new_chat",
    });
    setTimer("session", MAX_SESSION_MS, () => deactivate("silence_timeout"));
    dispatch({ type: "ENABLE" });
  }

  function toggle() {
    if (stateRef.current === "off" && !starting.current) void activate();
    else deactivate();
  }

  function teardown() {
    // Unmount without deactivate — navigating away mid-session. A mic session
    // still starting would otherwise finish after this, open the mic, and
    // flag later text turns as voice turns.
    trackInterruptedTurn();
    activation.current += 1;
    setVoiceTurnActive(false);
    clearTimers();
    // Off before the player stops: its idle callback would otherwise finish
    // the turn it just reported as dropped.
    dispatch({ type: "DISABLE" });
    playerRef.current?.destroy();
    void vadRef.current?.destroy();
  }

  useInsertionEffect(() => {
    latestDeactivate.current = deactivate;
  });

  useEffect(() => {
    if (stateRef.current === "thinking" || stateRef.current === "speaking") {
      consumeReply();
    }
  }, [messages]);

  // The turn ending is the cue to flush, never the cue to reopen the mic —
  // the reply finishes seconds before the speech does. And it is the turn,
  // not the stream: a reconnect closes the socket mid-turn.
  useEffect(() => {
    const finished = wasInFlight.current && !isReplyInFlight;
    wasInFlight.current = isReplyInFlight;
    const speaking =
      stateRef.current === "thinking" || stateRef.current === "speaking";
    if (finished && speaking) finishReply();
  }, [isReplyInFlight]);

  useEffect(() => {
    if (!enabled && stateRef.current !== "off") deactivate();
  }, [enabled]);

  // Asked for on the previous mount, from the composer of a chat that did not
  // exist yet. The audio element was already unlocked by that click.
  useEffect(() => {
    if (enabled && sessionId && takeVoiceStart()) void activate();
  }, [enabled, sessionId]);

  useEffect(() => teardown, []);

  return {
    state,
    isActive: state !== "off",
    isStarting,
    statusLabel: describeVoiceState(state),
    toggle,
    failure,
    retryFailedUtterance,
    downloadFailedUtterance,
  };
}
