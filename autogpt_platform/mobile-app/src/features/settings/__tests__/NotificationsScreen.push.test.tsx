import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react-native";
import { AccessibilityInfo, AppState, Linking } from "react-native";

import NotificationsScreen from "@/app/(app)/notifications";
import { isPushOff, showPreviews } from "@/features/push/pushState";
import {
  pushStatus,
  registerForPush,
  turnPushOff,
  updatePreviews,
} from "@/features/push/registerForPush";
import {
  getNotificationPreferences,
  getTimezone,
  updateNotificationPreferences,
  type NotificationPreferences,
} from "@/lib/api/preferences";

jest.mock("expo-router", () => ({
  router: { navigate: jest.fn() },
  useNavigation: () => ({ dispatch: jest.fn() }),
}));
jest.mock("expo-router/react-navigation", () => ({
  DrawerActions: { openDrawer: jest.fn() },
}));
jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("@/lib/session", () => ({ sessionGeneration: () => 1 }));
jest.mock("@/lib/api/preferences", () => ({
  ...jest.requireActual("@/lib/api/preferences"),
  getNotificationPreferences: jest.fn(),
  getTimezone: jest.fn(),
  updateNotificationPreferences: jest.fn(),
  updateTimezone: jest.fn(),
}));
jest.mock("@/features/push/registerForPush", () => ({
  pushStatus: jest.fn(),
  registerForPush: jest.fn(),
  turnPushOff: jest.fn(async () => undefined),
  updatePreviews: jest.fn(async () => true),
}));
jest.mock("@/features/push/pushState", () => ({
  hasAskedForPush: jest.fn(() => false),
  markAskedForPush: jest.fn(),
  showPreviews: jest.fn(() => true),
  saveShowPreviews: jest.fn(),
  isPushOff: jest.fn(() => false),
  savePushOff: jest.fn(),
}));

const saved: NotificationPreferences = {
  email: "learner@example.com",
  briefing_frequency: "WEEKLY",
  alerts_enabled: true,
  store_verdicts_enabled: false,
  daily_limit: 3,
};

let client: QueryClient;
let foreground: () => void;

async function renderScreen() {
  await render(
    <QueryClientProvider client={client}>
      <NotificationsScreen />
    </QueryClientProvider>,
  );
  await screen.findByText("Email");
}

function pushSwitch() {
  return screen.getByRole("switch", { name: "Push notifications" });
}

function previewsSwitch() {
  return screen.getByRole("switch", { name: "Show previews" });
}

beforeEach(() => {
  client = new QueryClient({
    // No garbage-collection timers, which would hold Jest open after the run.
    defaultOptions: {
      queries: { retry: false, gcTime: Infinity },
      mutations: { gcTime: Infinity },
    },
  });
  jest.mocked(getNotificationPreferences).mockResolvedValue(saved);
  jest.mocked(getTimezone).mockResolvedValue({ timezone: "Europe/Madrid" });
  jest.mocked(updateNotificationPreferences).mockImplementation(async (next) => next);
  jest.mocked(pushStatus).mockResolvedValue("off");
  jest.mocked(showPreviews).mockReturnValue(true);
  jest.mocked(isPushOff).mockReturnValue(false);
  jest.spyOn(AppState, "addEventListener").mockImplementation((_event, listener) => {
    foreground = () => listener("active");
    return { remove: jest.fn() };
  });
});

afterEach(async () => {
  await cleanup();
  client.clear();
  jest.clearAllMocks();
  jest.restoreAllMocks();
});

it("turns push on from the switch and registers the phone", async () => {
  let finish: (status: "on") => void = () => {};
  jest.mocked(registerForPush).mockReturnValue(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  await renderScreen();
  expect(await screen.findByText("Push")).toBeTruthy();
  expect(pushSwitch()).not.toBeChecked();
  expect(previewsSwitch()).toBeDisabled();

  await fireEvent.press(pushSwitch());

  expect(registerForPush).toHaveBeenCalledWith({ prompt: true });
  await waitFor(() => expect(pushSwitch()).toBeDisabled());
  expect(previewsSwitch()).toBeDisabled();
  await act(async () => finish("on"));
  expect(pushSwitch()).toBeChecked();
  expect(pushSwitch()).not.toBeDisabled();
  expect(previewsSwitch()).not.toBeDisabled();
});

it("turns push off and removes the phone", async () => {
  jest.mocked(pushStatus).mockResolvedValue("on");
  await renderScreen();
  await waitFor(() => expect(pushSwitch()).toBeChecked());

  await fireEvent.press(pushSwitch());

  await waitFor(() => expect(pushSwitch()).not.toBeChecked());
  expect(turnPushOff).toHaveBeenCalledTimes(1);
  expect(registerForPush).not.toHaveBeenCalled();
  expect(previewsSwitch()).toBeDisabled();
});

it("re-registers with previews off when the previews switch is turned off", async () => {
  jest.mocked(pushStatus).mockResolvedValue("on");
  await renderScreen();
  await waitFor(() => expect(previewsSwitch()).toBeChecked());

  await fireEvent.press(previewsSwitch());

  await waitFor(() => expect(previewsSwitch()).not.toBeDisabled());
  expect(previewsSwitch()).not.toBeChecked();
  expect(updatePreviews).toHaveBeenCalledWith(false);
  expect(registerForPush).not.toHaveBeenCalled();
});

it("puts previews back and keeps push on when the server can't be told", async () => {
  const announce = jest
    .spyOn(AccessibilityInfo, "announceForAccessibility")
    .mockImplementation(() => {});
  jest.mocked(pushStatus).mockResolvedValue("on");
  jest.mocked(updatePreviews).mockResolvedValueOnce(false);
  await renderScreen();
  await waitFor(() => expect(previewsSwitch()).toBeChecked());

  await fireEvent.press(previewsSwitch());

  expect(await screen.findByText("Couldn't change previews. Try again.")).toBeTruthy();
  expect(previewsSwitch()).toBeChecked();
  expect(pushSwitch()).toBeChecked();
  expect(announce).toHaveBeenCalledWith("Couldn't change previews. Try again.");
});

it("keeps the Push group when the account's settings don't load", async () => {
  jest.mocked(pushStatus).mockResolvedValue("on");
  jest.mocked(getNotificationPreferences).mockRejectedValue(new Error("offline"));
  await render(
    <QueryClientProvider client={client}>
      <NotificationsScreen />
    </QueryClientProvider>,
  );

  expect(await screen.findByText("Your settings didn't load. Try again.")).toBeTruthy();
  await waitFor(() => expect(pushSwitch()).toBeChecked());
  expect(previewsSwitch()).not.toBeDisabled();
});

it("shows the way to system settings when the phone has notifications denied", async () => {
  const openSettings = jest.spyOn(Linking, "openSettings").mockResolvedValue(undefined);
  jest.mocked(registerForPush).mockResolvedValue("denied");
  await renderScreen();
  await screen.findByText("Push");

  await fireEvent.press(pushSwitch());

  expect(
    await screen.findByText("Notifications are off for AutoGPT in your phone's settings."),
  ).toBeTruthy();
  expect(screen.queryByRole("switch", { name: "Push notifications" })).toBeNull();
  expect(screen.queryByText("Couldn't save. Try again.")).toBeNull();
  expect(screen.queryByText("Couldn't turn on notifications. Try again.")).toBeNull();

  await fireEvent.press(screen.getByRole("button", { name: "Open settings" }));
  expect(openSettings).toHaveBeenCalledTimes(1);

  jest.mocked(pushStatus).mockResolvedValue("on");
  await act(async () => foreground());
  await waitFor(() => expect(pushSwitch()).toBeChecked());
});

it("says why the switch went back when the phone couldn't be registered", async () => {
  const announce = jest
    .spyOn(AccessibilityInfo, "announceForAccessibility")
    .mockImplementation(() => {});
  jest.mocked(registerForPush).mockResolvedValue("off");
  await renderScreen();
  await screen.findByText("Push");

  await fireEvent.press(pushSwitch());

  expect(await screen.findByText("Couldn't turn on notifications. Try again.")).toBeTruthy();
  expect(pushSwitch()).not.toBeChecked();
  expect(announce).toHaveBeenCalledWith("Couldn't turn on notifications. Try again.");

  jest.mocked(registerForPush).mockResolvedValue("on");
  await fireEvent.press(pushSwitch());

  await waitFor(() => expect(pushSwitch()).toBeChecked());
  expect(screen.queryByText("Couldn't turn on notifications. Try again.")).toBeNull();
});

it("shows no Push group on a simulator", async () => {
  jest.mocked(pushStatus).mockResolvedValue("unavailable");
  await renderScreen();
  await waitFor(() => expect(pushStatus).toHaveBeenCalled());

  expect(screen.queryByText("Push")).toBeNull();
  expect(screen.queryByRole("switch", { name: "Push notifications" })).toBeNull();
  expect(screen.getByRole("switch", { name: "Alerts" })).toBeTruthy();
});

it("keeps the Email group working", async () => {
  await renderScreen();
  await screen.findByText("Push");

  await fireEvent.press(screen.getByRole("switch", { name: "Alerts" }));

  await waitFor(() =>
    expect(updateNotificationPreferences).toHaveBeenCalledWith({
      ...saved,
      alerts_enabled: false,
    }),
  );
  expect(registerForPush).not.toHaveBeenCalled();
  expect(turnPushOff).not.toHaveBeenCalled();
});
