import { useEffect, useRef, useState } from "react";
import { trackInterview } from "../../../../tracking";
import {
  createCallContext,
  createCallPlayer,
  openMicrophone,
  releasePlayer,
  watchMicrophone,
} from "./audioGraph";
import { closeContext, stopTracks } from "./connection";
import { MIC_CHECK_WINDOW_MS } from "./helpers";

export type MicCheckStatus = "listening" | "unheard";

type MicCheckOutcome = "heard" | "unheard" | "cancelled" | "refused";

function reportOutcome(outcome: MicCheckOutcome) {
  trackInterview("voice_interview_mic_check", { outcome });
}

interface Args {
  // The person was heard: the call starts on the audio the check's click
  // started and the microphone it opened, which are the call's from here.
  onHeard: (
    context: AudioContext,
    player: HTMLAudioElement,
    microphone: MediaStream,
  ) => void;
  onRefused: (error: unknown) => void;
}

interface Listening {
  context: AudioContext;
  player: HTMLAudioElement;
  microphone: MediaStream | null;
  stop: () => void;
}

// Before a call after one that heard nothing: the microphone opens and its
// level is read in the browser until the person is heard, or for a while.
// Nothing is sent anywhere, and the microphone is let go whenever the check
// is left.
export function useMicCheck(args: Args) {
  const argsRef = useRef(args);
  useEffect(() => {
    argsRef.current = args;
  });
  const [status, setStatus] = useState<MicCheckStatus | null>(null);
  const [level, setLevel] = useState(0);
  const attemptRef = useRef(0);
  const listeningRef = useRef<Listening | null>(null);

  useEffect(
    () => () => {
      attemptRef.current += 1;
      release();
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps -- lets the check go once, when the step goes; release reads only refs
    [],
  );

  // Inside the click: a browser starts the call's audio only from a gesture.
  function open() {
    const context = createCallContext();
    void listen(context, createCallPlayer(context));
  }

  async function listen(context: AudioContext, player: HTMLAudioElement) {
    release();
    const attempt = ++attemptRef.current;
    const listening: Listening = {
      context,
      player,
      microphone: null,
      stop: () => undefined,
    };
    listeningRef.current = listening;
    setStatus("listening");
    setLevel(0);
    let microphone: MediaStream;
    try {
      microphone = await openMicrophone();
    } catch (error) {
      if (attempt !== attemptRef.current) return;
      release();
      setStatus(null);
      reportOutcome("refused");
      argsRef.current.onRefused(error);
      return;
    }
    if (attempt !== attemptRef.current) {
      stopTracks(microphone);
      return;
    }
    listening.microphone = microphone;
    const timer = setTimeout(() => {
      if (listeningRef.current !== listening) return;
      release();
      setLevel(0);
      setStatus("unheard");
      reportOutcome("unheard");
    }, MIC_CHECK_WINDOW_MS);
    const stopWatch = watchMicrophone(context, microphone, {
      onLevel: setLevel,
      onHeard() {
        if (listeningRef.current !== listening) return;
        listening.stop();
        listeningRef.current = null;
        setStatus(null);
        setLevel(0);
        reportOutcome("heard");
        argsRef.current.onHeard(context, player, microphone);
      },
    });
    listening.stop = () => {
      clearTimeout(timer);
      stopWatch();
    };
  }

  function release() {
    const listening = listeningRef.current;
    listeningRef.current = null;
    if (!listening) return;
    listening.stop();
    if (listening.microphone) stopTracks(listening.microphone);
    releasePlayer(listening.player);
    closeContext(listening.context);
  }

  // Leaving a check that still listens ends it; one that already said it
  // heard nothing ended then.
  function cancel() {
    if (listeningRef.current) reportOutcome("cancelled");
    attemptRef.current += 1;
    release();
    setStatus(null);
    setLevel(0);
  }

  return { status, level, open, cancel };
}

export type MicCheck = ReturnType<typeof useMicCheck>;
