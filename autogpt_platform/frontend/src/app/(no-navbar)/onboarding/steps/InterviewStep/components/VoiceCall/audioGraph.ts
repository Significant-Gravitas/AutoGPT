// The call's audio in the page, beside its room: the context and the player
// the click starts, the microphone, and the levels mix the call's aura moves
// with. The room publishes the microphone and plays Otto through the player
// (callRoom).

// Otto's track counts as carrying sound once a sample in it reaches this
// level (about -34 dBFS); it is read this often until it does.
const SOUND_LEVEL = 0.02;
const SOUND_POLL_MS = 50;
// The microphone hears the person once it carries sound on this many polls
// in a row (about 200 ms), so a single click or knock does not count.
const HEARD_POLLS = 4;
// The microphone's level meter: its steps, and the sample level that fills
// it.
export const LEVEL_STEPS = 5;
const FULL_LEVEL = 0.25;

export interface CallAudio {
  // The person's voice and Otto's mixed, for the call's aura.
  levels: MediaStream;
  // Mixes Otto's speech from the call's room into the levels, telling
  // *onSound* once, when it first carries sound.
  listen(track: MediaStreamTrack, onSound?: () => void): void;
  // Releases the microphone now.
  mute(): void;
  // Releases the microphone and closes the context.
  close(): void;
}

// Browsers only let a page start audio from a gesture, so the context is made
// inside the click that starts or rejoins the call, before anything awaits.
export function createCallContext() {
  const context = new AudioContext({ latencyHint: "interactive" });
  void context.resume().catch(() => undefined);
  return context;
}

// Otto's speech plays through an audio element, which a browser lets play
// only once a gesture has started it: it is made, and started on silence,
// inside the same click.
export function createCallPlayer(context: AudioContext) {
  const player = new Audio();
  player.autoplay = true;
  player.srcObject = context.createMediaStreamDestination().stream;
  void player.play().catch(() => undefined);
  return player;
}

export function releasePlayer(player: HTMLAudioElement) {
  player.pause();
  player.srcObject = null;
}

export function openMicrophone() {
  return navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
}

interface MicrophoneWatch {
  // How loud the microphone is, in the meter's steps, on every poll.
  onLevel: (level: number) => void;
  // Once, when the microphone first carries sound long enough.
  onHeard: () => void;
}

// Reads the microphone's level in the browser, as Otto's track is read for
// sound; returns a stop that lets the reading go.
export function watchMicrophone(
  context: AudioContext,
  microphone: MediaStream,
  { onLevel, onHeard }: MicrophoneWatch,
) {
  const source = context.createMediaStreamSource(microphone);
  const analyser = context.createAnalyser();
  source.connect(analyser);
  const samples = new Float32Array(analyser.fftSize);
  let soundPolls = 0;
  const watch = setInterval(() => {
    analyser.getFloatTimeDomainData(samples);
    const peak = samples.reduce(
      (loudest, sample) => Math.max(loudest, Math.abs(sample)),
      0,
    );
    onLevel(
      Math.min(LEVEL_STEPS, Math.round((peak / FULL_LEVEL) * LEVEL_STEPS)),
    );
    soundPolls = peak >= SOUND_LEVEL ? soundPolls + 1 : 0;
    if (soundPolls < HEARD_POLLS) return;
    stop();
    onHeard();
  }, SOUND_POLL_MS);

  function stop() {
    clearInterval(watch);
    source.disconnect();
  }

  return stop;
}

// What the browser applied to the microphone it opened, as
// `interview_started` reports it; null where the browser does not say.
export function microphoneSettingsOf(microphone: MediaStream) {
  const settings = microphone.getAudioTracks()[0]?.getSettings() ?? {};
  return {
    echo_cancellation: flagOf(settings.echoCancellation),
    noise_suppression: flagOf(settings.noiseSuppression),
    auto_gain_control: flagOf(settings.autoGainControl),
  };
}

export type MicrophoneSettings = ReturnType<typeof microphoneSettingsOf>;

function flagOf(value: unknown) {
  return typeof value === "boolean" ? value : null;
}

export function createCallAudio(
  context: AudioContext,
  microphone: MediaStream,
): CallAudio {
  const source = context.createMediaStreamSource(microphone);
  const mix = context.createMediaStreamDestination();
  source.connect(mix);
  const roomSources: MediaStreamAudioSourceNode[] = [];
  const soundWatches = new Set<ReturnType<typeof setInterval>>();
  let isMicrophoneOpen = true;
  let isClosed = false;

  function mute() {
    if (!isMicrophoneOpen) return;
    isMicrophoneOpen = false;
    microphone.getTracks().forEach((track) => track.stop());
    source.disconnect();
  }

  function watchForSound(otto: AudioNode, onSound: () => void) {
    const analyser = context.createAnalyser();
    otto.connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    const watch = setInterval(() => {
      analyser.getFloatTimeDomainData(samples);
      if (!samples.some((sample) => Math.abs(sample) >= SOUND_LEVEL)) return;
      clearInterval(watch);
      soundWatches.delete(watch);
      onSound();
    }, SOUND_POLL_MS);
    soundWatches.add(watch);
  }

  return {
    levels: mix.stream,
    listen(track, onSound) {
      if (isClosed) return;
      const otto = context.createMediaStreamSource(new MediaStream([track]));
      otto.connect(mix);
      roomSources.push(otto);
      if (onSound) watchForSound(otto, onSound);
    },
    mute,
    close() {
      if (isClosed) return;
      isClosed = true;
      mute();
      soundWatches.forEach((watch) => clearInterval(watch));
      soundWatches.clear();
      roomSources.forEach((otto) => otto.disconnect());
      void context.close().catch(() => undefined);
    },
  };
}
