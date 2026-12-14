import {
  type FakeAudioContext,
  fakeMediaStream,
  installVoiceFakes,
  type VoiceFakes,
} from "@/tests/integrations/voice-fakes";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  createCallAudio,
  createCallContext,
  createCallPlayer,
  microphoneSettingsOf,
  openMicrophone,
  LEVEL_STEPS,
  releasePlayer,
  watchMicrophone,
} from "../audioGraph";

let fakes: VoiceFakes;

beforeEach(() => {
  fakes = installVoiceFakes();
});

afterEach(() => {
  vi.useRealTimers();
  fakes.uninstall();
});

const OTTO = { kind: "audio", id: "otto-track" } as unknown as MediaStreamTrack;

function callAudio({ isOttoHeard = false } = {}) {
  const context = createCallContext();
  const microphone = fakeMediaStream();
  const onHearing = vi.fn();
  const audio = createCallAudio(context, microphone, {
    isOttoHeard,
    onHearing,
  });
  return {
    audio,
    microphone,
    onHearing,
    context: context as unknown as FakeAudioContext,
  };
}

describe("what the browser applied to the microphone", () => {
  it("reads echo cancellation, noise suppression and gain control off its track", () => {
    expect(microphoneSettingsOf(fakeMediaStream())).toEqual({
      echo_cancellation: true,
      noise_suppression: true,
      auto_gain_control: false,
    });
  });

  it("says nothing of what the browser does not report", () => {
    const track = { kind: "audio", getSettings: () => ({ channelCount: 1 }) };
    const microphone = {
      getAudioTracks: () => [track],
    } as unknown as MediaStream;

    expect(microphoneSettingsOf(microphone)).toEqual({
      echo_cancellation: null,
      noise_suppression: null,
      auto_gain_control: null,
    });
  });

  it("says nothing for a stream with no microphone track", () => {
    const microphone = { getAudioTracks: () => [] } as unknown as MediaStream;

    expect(microphoneSettingsOf(microphone)).toEqual({
      echo_cancellation: null,
      noise_suppression: null,
      auto_gain_control: null,
    });
  });
});

describe("the call's audio", () => {
  it("asks for one echo-cancelled voice channel", async () => {
    await openMicrophone();

    expect(fakes.getUserMedia).toHaveBeenCalledWith({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  });

  it("starts the context in the click that opens it", () => {
    const context = createCallContext() as unknown as FakeAudioContext;

    expect(context.resume).toHaveBeenCalledTimes(1);
  });

  it("starts Otto's player on silence in the click, and lets it go", () => {
    const context = createCallContext();
    const player = createCallPlayer(context);

    expect(player.autoplay).toBe(true);
    expect(player.srcObject).not.toBeNull();

    releasePlayer(player);
    expect(player.srcObject).toBeNull();
  });

  it("mixes the person's voice into the levels the aura moves with", () => {
    const { audio } = callAudio();

    expect(audio.levels).toBeInstanceOf(MediaStream);
  });

  it("says once when Otto's speech first carries sound", async () => {
    vi.useFakeTimers();
    const { audio } = callAudio();
    const onSound = vi.fn();
    audio.listen(OTTO, onSound);

    await vi.advanceTimersByTimeAsync(200);
    expect(onSound).not.toHaveBeenCalled();

    fakes.ottoSounds();
    await vi.advanceTimersByTimeAsync(60);
    await vi.advanceTimersByTimeAsync(500);

    expect(onSound).toHaveBeenCalledTimes(1);
  });

  it("stops listening for Otto's sound once the call's audio is closed", async () => {
    vi.useFakeTimers();
    const { audio } = callAudio();
    const onSound = vi.fn();
    audio.listen(OTTO, onSound);

    audio.close();
    fakes.ottoSounds();
    await vi.advanceTimersByTimeAsync(500);

    expect(onSound).not.toHaveBeenCalled();
  });

  it("releases the microphone at once on mute, and keeps the context", () => {
    const { audio, microphone, context } = callAudio();

    audio.mute();
    audio.mute();

    expect(microphone.getTracks()[0].stop).toHaveBeenCalledTimes(1);
    expect(context.close).not.toHaveBeenCalled();
  });

  it("closes everything once, and mixes nothing in after", () => {
    const { audio, microphone, context } = callAudio();

    audio.close();
    audio.close();
    audio.listen(OTTO, vi.fn());

    expect(microphone.getTracks()[0].stop).toHaveBeenCalledTimes(1);
    expect(context.close).toHaveBeenCalledTimes(1);
  });
});

describe("the microphone check's reading", () => {
  function watch() {
    vi.useFakeTimers();
    const context = createCallContext();
    const onLevel = vi.fn();
    const onHeard = vi.fn();
    const stop = watchMicrophone(context, fakeMediaStream(), {
      onLevel,
      onHeard,
    });
    return { onLevel, onHeard, stop };
  }

  it("hears the person once their voice lasts about 200 ms", () => {
    const { onHeard } = watch();

    fakes.personSpeaks();
    vi.advanceTimersByTime(150);
    expect(onHeard).not.toHaveBeenCalled();
    vi.advanceTimersByTime(50);

    expect(onHeard).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(500);
    expect(onHeard).toHaveBeenCalledTimes(1);
  });

  it("does not take a single click for the person's voice", () => {
    const { onHeard } = watch();

    for (let click = 0; click < 10; click += 1) {
      fakes.personSpeaks(0.9);
      vi.advanceTimersByTime(50);
      fakes.personFallsSilent();
      vi.advanceTimersByTime(100);
    }

    expect(onHeard).not.toHaveBeenCalled();
  });

  it("reads the microphone's level into the meter's steps, and Otto's sound not at all", () => {
    const { onLevel } = watch();

    fakes.ottoSounds();
    vi.advanceTimersByTime(50);
    expect(onLevel).toHaveBeenLastCalledWith(0);
    fakes.personSpeaks(0.1);
    vi.advanceTimersByTime(50);
    expect(onLevel).toHaveBeenLastCalledWith(2);
    fakes.personSpeaks(0.9);
    vi.advanceTimersByTime(50);
    expect(onLevel).toHaveBeenLastCalledWith(LEVEL_STEPS);
  });

  it("reads nothing more once stopped", () => {
    const { onLevel, onHeard, stop } = watch();

    stop();
    fakes.personSpeaks();
    vi.advanceTimersByTime(1_000);

    expect(onLevel).not.toHaveBeenCalled();
    expect(onHeard).not.toHaveBeenCalled();
  });
});

describe("hearing the person on a call", () => {
  // A call past Otto's first turn: he spoke, then has been quiet past the
  // pause he takes between phrases.
  function pastOttosFirstTurn() {
    vi.useFakeTimers();
    const call = callAudio();
    call.audio.listen(OTTO);
    fakes.ottoSounds();
    vi.advanceTimersByTime(100);
    fakes.ottoFallsSilent();
    vi.advanceTimersByTime(500);
    return call;
  }

  it("hears the person once their microphone carries sound for about 200 ms", () => {
    const { onHearing } = pastOttosFirstTurn();

    fakes.personSpeaks();
    vi.advanceTimersByTime(150);
    expect(onHearing).not.toHaveBeenCalled();
    vi.advanceTimersByTime(50);

    expect(onHearing).toHaveBeenCalledExactlyOnceWith(true);
  });

  it("says only when hearing starts and stops, not on every read", () => {
    const { onHearing } = pastOttosFirstTurn();

    fakes.personSpeaks();
    vi.advanceTimersByTime(3_000);
    fakes.personFallsSilent();
    vi.advanceTimersByTime(3_000);

    expect(onHearing.mock.calls).toEqual([[true], [false]]);
  });

  it("does not take a single knock for the person", () => {
    const { onHearing } = pastOttosFirstTurn();

    for (let knock = 0; knock < 10; knock += 1) {
      fakes.personSpeaks(0.9);
      vi.advanceTimersByTime(50);
      fakes.personFallsSilent();
      vi.advanceTimersByTime(100);
    }

    expect(onHearing).not.toHaveBeenCalled();
  });

  it("stops hearing the person about a second after their microphone goes quiet", () => {
    const { onHearing } = pastOttosFirstTurn();
    fakes.personSpeaks();
    vi.advanceTimersByTime(200);

    fakes.personFallsSilent();
    vi.advanceTimersByTime(950);
    expect(onHearing).toHaveBeenLastCalledWith(true);
    vi.advanceTimersByTime(50);

    expect(onHearing).toHaveBeenLastCalledWith(false);
  });

  it("keeps hearing the person through a pause shorter than a second", () => {
    const { onHearing } = pastOttosFirstTurn();
    fakes.personSpeaks();
    vi.advanceTimersByTime(200);

    fakes.personFallsSilent();
    vi.advanceTimersByTime(600);
    fakes.personSpeaks();
    vi.advanceTimersByTime(100);

    expect(onHearing.mock.calls).toEqual([[true]]);
  });

  it("never hears the person over Otto's voice, nor in the 500 ms after it", () => {
    const { onHearing } = pastOttosFirstTurn();
    fakes.personSpeaks();
    vi.advanceTimersByTime(200);
    expect(onHearing).toHaveBeenLastCalledWith(true);

    // Otto speaks over the person: they stop being heard at once.
    fakes.ottoSounds();
    vi.advanceTimersByTime(50);
    expect(onHearing).toHaveBeenLastCalledWith(false);
    vi.advanceTimersByTime(2_000);
    expect(onHearing).toHaveBeenCalledTimes(2);

    // The microphone's run starts over only once Otto has been quiet 500 ms.
    fakes.ottoFallsSilent();
    vi.advanceTimersByTime(650);
    expect(onHearing).toHaveBeenCalledTimes(2);
    vi.advanceTimersByTime(50);

    expect(onHearing).toHaveBeenLastCalledWith(true);
  });

  it("does not hear the person before Otto's first sound on a fresh call", () => {
    vi.useFakeTimers();
    const { audio, onHearing } = callAudio();
    audio.listen(OTTO);

    fakes.personSpeaks();
    vi.advanceTimersByTime(5_000);

    expect(onHearing).not.toHaveBeenCalled();
  });

  it("hears the person at once on a call rejoined past Otto's first turn", () => {
    vi.useFakeTimers();
    const { onHearing } = callAudio({ isOttoHeard: true });

    fakes.personSpeaks();
    vi.advanceTimersByTime(200);

    expect(onHearing).toHaveBeenCalledExactlyOnceWith(true);
  });

  it("stops hearing the person the moment the microphone is muted, and reads it no more", () => {
    const { audio, onHearing } = pastOttosFirstTurn();
    fakes.personSpeaks();
    vi.advanceTimersByTime(200);

    audio.mute();
    expect(onHearing).toHaveBeenLastCalledWith(false);
    vi.advanceTimersByTime(2_000);

    expect(onHearing.mock.calls).toEqual([[true], [false]]);
  });

  it("stops hearing the person when the call's audio closes, and reads it no more", () => {
    const { audio, onHearing } = pastOttosFirstTurn();
    fakes.personSpeaks();
    vi.advanceTimersByTime(200);

    audio.close();
    expect(onHearing).toHaveBeenLastCalledWith(false);
    fakes.personFallsSilent();
    fakes.personSpeaks();
    vi.advanceTimersByTime(2_000);

    expect(onHearing.mock.calls).toEqual([[true], [false]]);
  });

  it("still tells of Otto's first sound after the microphone is muted", () => {
    vi.useFakeTimers();
    const { audio } = callAudio();
    const onSound = vi.fn();
    audio.listen(OTTO, onSound);

    audio.mute();
    fakes.ottoSounds();
    vi.advanceTimersByTime(50);

    expect(onSound).toHaveBeenCalledTimes(1);
  });
});
