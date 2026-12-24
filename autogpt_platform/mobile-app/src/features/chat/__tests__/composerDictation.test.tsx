import { cleanup, render, screen } from "@testing-library/react-native";

import { Composer } from "../components/Composer";

const mockStart = jest.fn(async () => {});

jest.mock("react-native-safe-area-context", () => ({
  useSafeAreaInsets: () => ({ top: 0, bottom: 0 }),
}));
jest.mock("../components/DictationField", () => ({ DictationField: () => null }));
jest.mock("../useDictation", () => ({
  useDictation: () => ({
    recorder: {},
    isActive: false,
    isTranscribing: false,
    error: null,
    start: mockStart,
    cancel: jest.fn(),
    confirm: jest.fn(),
  }),
}));

afterEach(async () => {
  mockStart.mockClear();
  await cleanup();
});

test("a composer opened by a dictation shortcut starts listening at once", async () => {
  const expiresAt = Date.now() + 1000;
  const shortcut = { expiresAt, isFocused: () => true, onBlur: () => () => {} };
  await render(<Composer onSend={() => true} takeDictationShortcut={() => shortcut} />);

  expect(mockStart).toHaveBeenCalledWith(shortcut);
});

test("an ordinary composer waits for the mic button", async () => {
  await render(<Composer onSend={() => true} initialText="Hello" />);

  expect(screen.getByDisplayValue("Hello")).toBeOnTheScreen();
  expect(mockStart).not.toHaveBeenCalled();
});
