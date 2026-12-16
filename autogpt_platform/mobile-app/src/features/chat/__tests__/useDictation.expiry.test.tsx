import { act, renderHook } from "@testing-library/react-native";
import { requestRecordingPermissionsAsync } from "expo-audio";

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

test("does not record if a shortcut expires while the recorder prepares", async () => {
  const now = Date.now();
  const clock = jest.spyOn(Date, "now").mockReturnValue(now);
  try {
    jest.mocked(requestRecordingPermissionsAsync).mockResolvedValueOnce({
      granted: true,
    } as Awaited<ReturnType<typeof requestRecordingPermissionsAsync>>);
    mockRecorder.prepareToRecordAsync.mockImplementationOnce(async () => {
      clock.mockReturnValue(now + 1000);
    });
    const { result } = await renderHook(() => useDictation({
      getDraft: () => "",
      onText: () => {},
    }));

    await act(async () => {
      await result.current.start(now + 1000);
    });

    expect(mockRecorder.prepareToRecordAsync).toHaveBeenCalled();
    expect(mockRecorder.record).not.toHaveBeenCalled();
    expect(mockRecorder.stop).toHaveBeenCalled();
  } finally {
    clock.mockRestore();
  }
});
