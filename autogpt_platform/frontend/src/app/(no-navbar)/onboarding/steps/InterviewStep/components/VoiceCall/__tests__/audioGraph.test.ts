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

function callAudio() {
  const context = createCallContext();
  const microphone = fakeMediaStream();
  const audio = createCallAudio(context, microphone);
  return {
    audio,
    microphone,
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
