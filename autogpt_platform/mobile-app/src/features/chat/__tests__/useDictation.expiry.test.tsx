import { act, renderHook } from "@testing-library/react-native";
import { requestRecordingPermissionsAsync } from "expo-audio";

import { transcribe } from "@/lib/api/transcribe";
import { MAX_DICTATION_MS } from "../dictationHelpers";
import { useDictation } from "../useDictation";

const mockRecorder = {
  prepareToRecordAsync: jest.fn(async () => {}),
  record: jest.fn(),
  stop: jest.fn(async () => {}),
};

jest.mock("expo-audio", () => ({
  RecordingPresets: { HIGH_QUALITY: {} },
  requestRecordingPermissionsAsync: jest.fn(),
  setAudioModeAsync: jest.fn(async () => {}),
  useAudioRecorder: () => mockRecorder,
}));
jest.mock("@/lib/api/transcribe", () => ({ transcribe: jest.fn() }));

beforeEach(() => {
  jest.clearAllMocks();
  jest.mocked(requestRecordingPermissionsAsync).mockResolvedValue({
    granted: true,
  } as Awaited<ReturnType<typeof requestRecordingPermissionsAsync>>);
});

test("does not record if a shortcut expires while the recorder prepares", async () => {
  const now = Date.now();
  const clock = jest.spyOn(Date, "now").mockReturnValue(now);
  try {
    mockRecorder.prepareToRecordAsync.mockImplementationOnce(async () => {
      clock.mockReturnValue(now + 1000);
    });
    const { result } = await renderHook(() => useDictation({
      getDraft: () => "",
      onText: () => {},
    }));

    await act(async () => {
      await result.current.start({
        expiresAt: now + 1000,
        isFocused: () => true,
        onBlur: () => () => {},
      });
    });

    expect(mockRecorder.prepareToRecordAsync).toHaveBeenCalled();
    expect(mockRecorder.record).not.toHaveBeenCalled();
    expect(mockRecorder.stop).toHaveBeenCalled();
  } finally {
    clock.mockRestore();
  }
});

test("a shortcut cannot start recording after Home loses focus during preparation", async () => {
  let blur = () => {};
  mockRecorder.prepareToRecordAsync.mockImplementationOnce(async () => blur());
  const { result } = await renderHook(() => useDictation({ getDraft: () => "", onText: () => {} }));
  await act(async () => {
    await result.current.start({
      expiresAt: Date.now() + 1000,
      isFocused: () => true,
      onBlur(listener) {
        blur = listener;
        return () => {};
      },
    });
  });
  expect(mockRecorder.record).not.toHaveBeenCalled();
  expect(mockRecorder.stop).toHaveBeenCalled();
});

test("the time limit stops a shortcut recording without transcribing it", async () => {
  jest.useFakeTimers();
  try {
    const { result } = await renderHook(() => useDictation({ getDraft: () => "", onText: () => {} }));
    await act(async () => {
      await result.current.start({
        expiresAt: Date.now() + 1000,
        isFocused: () => true,
        onBlur: () => () => {},
      });
    });
    expect(mockRecorder.record).toHaveBeenCalled();
    await act(async () => {
      await jest.advanceTimersByTimeAsync(MAX_DICTATION_MS);
    });
    expect(mockRecorder.stop).toHaveBeenCalled();
    expect(transcribe).not.toHaveBeenCalled();
  } finally {
    jest.useRealTimers();
  }
});
