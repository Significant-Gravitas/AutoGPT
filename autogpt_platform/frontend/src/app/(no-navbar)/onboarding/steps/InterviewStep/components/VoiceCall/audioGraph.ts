// The call's audio in the page, beside its room: the context and the player
// the click starts, the microphone, and the levels mix the call's aura moves
// with. The room publishes the microphone and plays Otto through the player
// (callRoom).

// A track counts as carrying sound once a sample in it reaches this level
// (about -34 dBFS); the call's audio is read this often.
const SOUND_LEVEL = 0.02;
const SOUND_POLL_MS = 50;
// The microphone hears the person once it carries sound on this many polls
// in a row (about 200 ms), so a single click or knock does not count.
const HEARD_POLLS = 4;
// On a call the person stops being heard once the microphone has been quiet
// this many polls (about 1 s). Otto pauses up to about 400 ms between
// phrases, so the microphone is not read as the person until he has been
// quiet this many polls (500 ms).
const QUIET_POLLS = 20;
const OTTO_QUIET_POLLS = 10;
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

interface CallHearing {
  // Otto has been heard on this call already, as on a call rejoined after a
  // drop. Until he has, the relay keeps the microphone closed, so the person
  // is not heard before then.
  isOttoHeard: boolean;
  // When the person starts and stops being heard: their microphone carries
  // sound while Otto's speech does not.
  onHearing: (isHearing: boolean) => void;
}

// The loudest sample *node* carries, read off an analyser fed by it.
function peakReader(context: AudioContext, node: AudioNode) {
  const analyser = context.createAnalyser();
  node.connect(analyser);
  const samples = new Float32Array(analyser.fftSize);
  return () => {
    analyser.getFloatTimeDomainData(samples);
    return samples.reduce(
      (loudest, sample) => Math.max(loudest, Math.abs(sample)),
      0,
    );
  };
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
  const readPeak = peakReader(context, source);
  let soundPolls = 0;
  const watch = setInterval(() => {
    const peak = readPeak();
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

// The call's audio: the mix for the aura, and one reading of Otto's speech
// and the person's microphone that says when Otto first carries sound and
// when the person is heard.
export function createCallAudio(
  context: AudioContext,
  microphone: MediaStream,
  { isOttoHeard, onHearing }: CallHearing,
): CallAudio {
  const source = context.createMediaStreamSource(microphone);
  const mix = context.createMediaStreamDestination();
  source.connect(mix);
  const readMicrophone = peakReader(context, source);
  const roomSources: MediaStreamAudioSourceNode[] = [];
  const ottos: { readPeak: () => number; onSound?: () => void }[] = [];
  let isMicrophoneOpen = true;
  let isClosed = false;
  let hasOttoSpoken = isOttoHeard;
  let ottoQuietPolls = OTTO_QUIET_POLLS;
  let soundPolls = 0;
  let quietPolls = 0;
  let isHearing = false;
  const reading = setInterval(read, SOUND_POLL_MS);

  function read() {
    let isOttoSounding = false;
    for (const otto of ottos) {
      if (otto.readPeak() < SOUND_LEVEL) continue;
      isOttoSounding = true;
      const onSound = otto.onSound;
      otto.onSound = undefined;
      onSound?.();
    }
    if (!isMicrophoneOpen) return;
    if (isOttoSounding) hasOttoSpoken = true;
    ottoQuietPolls = isOttoSounding ? 0 : ottoQuietPolls + 1;
    // Otto's own voice can reach the microphone, so it is not the person
    // while he speaks or just after.
    if (!hasOttoSpoken || ottoQuietPolls <= OTTO_QUIET_POLLS) {
      soundPolls = 0;
      hear(false);
      return;
    }
    const isSounding = readMicrophone() >= SOUND_LEVEL;
    soundPolls = isSounding ? soundPolls + 1 : 0;
    quietPolls = isSounding ? 0 : quietPolls + 1;
    if (soundPolls >= HEARD_POLLS) hear(true);
    else if (quietPolls >= QUIET_POLLS) hear(false);
  }

  // Says only a change, so a reader re-renders only when the person starts
  // or stops being heard.
  function hear(isHeard: boolean) {
    if (isHeard === isHearing) return;
    isHearing = isHeard;
    onHearing(isHeard);
  }

  function mute() {
    if (!isMicrophoneOpen) return;
    isMicrophoneOpen = false;
    microphone.getTracks().forEach((track) => track.stop());
    source.disconnect();
    hear(false);
  }

  return {
    levels: mix.stream,
    listen(track, onSound) {
      if (isClosed) return;
      const otto = context.createMediaStreamSource(new MediaStream([track]));
      otto.connect(mix);
      roomSources.push(otto);
      ottos.push({ readPeak: peakReader(context, otto), onSound });
    },
    mute,
    close() {
      if (isClosed) return;
      isClosed = true;
      mute();
      clearInterval(reading);
      roomSources.forEach((otto) => otto.disconnect());
      void context.close().catch(() => undefined);
    },
  };
}
