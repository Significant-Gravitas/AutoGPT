import { cleanup, fireEvent, render, screen } from "@testing-library/react-native";
import { Pressable, Text, View } from "react-native";

import { PushPrimer } from "../PushPrimer";
import { hasAskedForPush, isPushOff, markAskedForPush } from "../pushState";
import { pushStatus, registerForPush } from "../registerForPush";
import { usePushPrimer } from "../usePushPrimer";

jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("react-native-keyboard-controller", () =>
  jest.requireActual("react-native-keyboard-controller/jest"),
);
jest.mock("../registerForPush", () => ({
  pushStatus: jest.fn(),
  registerForPush: jest.fn(async () => "on"),
  turnPushOff: jest.fn(async () => undefined),
}));
jest.mock("../pushState", () => ({
  hasAskedForPush: jest.fn(),
  markAskedForPush: jest.fn(),
  showPreviews: jest.fn(() => true),
  saveShowPreviews: jest.fn(),
  isPushOff: jest.fn(() => false),
  savePushOff: jest.fn(),
}));

const TITLE = "Know when your team needs you";

// Stands in for the chat thread: its send button is the first message going out.
function Thread() {
  const primer = usePushPrimer();
  return (
    <View>
      <Pressable accessibilityRole="button" onPress={primer.offer}>
        <Text>Send</Text>
      </Pressable>
      <PushPrimer isVisible={primer.isVisible} onDone={primer.close} />
    </View>
  );
}

async function sendFirstMessage() {
  await fireEvent.press(screen.getByRole("button", { name: "Send" }));
}

let asked: boolean;

beforeEach(() => {
  asked = false;
  jest.mocked(hasAskedForPush).mockImplementation(() => asked);
  jest.mocked(markAskedForPush).mockImplementation(() => {
    asked = true;
  });
  jest.mocked(isPushOff).mockReturnValue(false);
  jest.mocked(pushStatus).mockResolvedValue("off");
});

afterEach(async () => {
  await cleanup();
  jest.clearAllMocks();
});

it("asks the system only after 'Turn on notifications'", async () => {
  await render(<Thread />);
  expect(screen.queryByText(TITLE)).toBeNull();

  await sendFirstMessage();

  expect(screen.getByText(TITLE)).toBeTruthy();
  expect(
    screen.getByText(
      "Get a notification when a reply is ready or something is waiting on your approval.",
    ),
  ).toBeTruthy();
  expect(registerForPush).not.toHaveBeenCalled();

  await fireEvent.press(screen.getByRole("button", { name: "Turn on notifications" }));

  expect(markAskedForPush).toHaveBeenCalledTimes(1);
  expect(registerForPush).toHaveBeenCalledWith({ prompt: true });
  expect(screen.queryByText(TITLE)).toBeNull();
});

it("does not come back after 'Not now'", async () => {
  await render(<Thread />);
  await sendFirstMessage();

  await fireEvent.press(screen.getByRole("button", { name: "Not now" }));

  expect(screen.queryByText(TITLE)).toBeNull();
  expect(markAskedForPush).toHaveBeenCalledTimes(1);
  expect(registerForPush).not.toHaveBeenCalled();

  await sendFirstMessage();
  expect(screen.queryByText(TITLE)).toBeNull();
});

it("stays away when push is on, switched off, or not possible on this phone", async () => {
  await render(<Thread />);

  jest.mocked(pushStatus).mockResolvedValue("on");
  await sendFirstMessage();
  jest.mocked(pushStatus).mockResolvedValue("unavailable");
  await sendFirstMessage();
  jest.mocked(pushStatus).mockResolvedValue("off");
  jest.mocked(isPushOff).mockReturnValue(true);
  await sendFirstMessage();

  expect(screen.queryByText(TITLE)).toBeNull();
});
