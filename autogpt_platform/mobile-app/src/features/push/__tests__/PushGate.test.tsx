import { act, cleanup, render, waitFor } from "@testing-library/react-native";
import * as Notifications from "expo-notifications";
import { router } from "expo-router";
import { AppState } from "react-native";

import { registerDevice } from "@/lib/api/push";
import { currentUserID } from "@/lib/auth/nativeSession";

import { PushGate } from "../PushGate";
import { savePushOff } from "../pushState";

const SESSION = "0b6f3c1e-5d2a-4c8b-9f1e-2a3b4c5d6e7f";
const TOKEN = "ExponentPushToken[phone]";

const mockStore = new Map<string, string>();

jest.mock("expo-secure-store", () => ({
  getItem: (key: string) => mockStore.get(key) ?? null,
  setItem: (key: string, value: string) => mockStore.set(key, value),
}));
jest.mock("expo-device", () => ({ isDevice: true }));
jest.mock("expo-constants", () => ({
  expoConfig: { version: "0.3.0", extra: { eas: { projectId: "project" } } },
}));
jest.mock("expo-router", () => ({
  router: { push: jest.fn(), navigate: jest.fn() },
}));
jest.mock("expo-notifications", () => ({
  AndroidImportance: { DEFAULT: 5, HIGH: 6 },
  setNotificationHandler: jest.fn(),
  setNotificationChannelAsync: jest.fn(async () => null),
  getPermissionsAsync: jest.fn(),
  requestPermissionsAsync: jest.fn(),
  getExpoPushTokenAsync: jest.fn(),
  setBadgeCountAsync: jest.fn(async () => true),
  addPushTokenListener: jest.fn(),
  addNotificationResponseReceivedListener: jest.fn(),
  getLastNotificationResponse: jest.fn(),
  clearLastNotificationResponse: jest.fn(),
}));
jest.mock("@/lib/api/push", () => ({
  registerDevice: jest.fn(async () => undefined),
  removeDevice: jest.fn(async () => undefined),
}));
jest.mock("@/lib/auth/nativeSession", () => ({ currentUserID: jest.fn() }));

const notifications = jest.mocked(Notifications);

let tap: (response: Notifications.NotificationResponse) => void;
let rollToken: (token: Notifications.DevicePushToken) => void;
let foreground: () => void;

function responseFor(data: Record<string, unknown>) {
  return {
    notification: { request: { content: { data } } },
  } as unknown as Notifications.NotificationResponse;
}

const reply = {
  kind: "reply",
  href: `/copilot?sessionId=${SESSION}`,
  account: "user-1",
};

beforeEach(() => {
  mockStore.clear();
  jest.mocked(currentUserID).mockReturnValue("user-1");
  notifications.getPermissionsAsync.mockResolvedValue({
    granted: true,
    status: "granted",
    canAskAgain: true,
    expires: "never",
  } as Notifications.NotificationPermissionsStatus);
  notifications.getExpoPushTokenAsync.mockResolvedValue({
    type: "expo",
    data: TOKEN,
  });
  notifications.getLastNotificationResponse.mockReturnValue(null);
  notifications.addNotificationResponseReceivedListener.mockImplementation(
    (listener) => {
      tap = listener;
      return { remove: jest.fn() };
    },
  );
  notifications.addPushTokenListener.mockImplementation((listener) => {
    rollToken = listener;
    return { remove: jest.fn() };
  });
  jest.spyOn(AppState, "addEventListener").mockImplementation((_event, listener) => {
    foreground = () => listener("active");
    return { remove: jest.fn() };
  });
});

afterEach(async () => {
  await cleanup();
  jest.clearAllMocks();
  jest.restoreAllMocks();
});

it("registers the phone when permission is already given", async () => {
  await render(<PushGate />);
  await waitFor(() => expect(registerDevice).toHaveBeenCalledTimes(1));
  expect(registerDevice).toHaveBeenCalledWith(
    expect.objectContaining({ expo_push_token: TOKEN, show_previews: true }),
  );
});

it("does not ask the system for permission by itself", async () => {
  notifications.getPermissionsAsync.mockResolvedValue({
    granted: false,
    status: "undetermined",
    canAskAgain: true,
    expires: "never",
  } as Notifications.NotificationPermissionsStatus);
  await render(<PushGate />);
  await waitFor(() => expect(notifications.getPermissionsAsync).toHaveBeenCalled());
  expect(notifications.requestPermissionsAsync).not.toHaveBeenCalled();
  expect(registerDevice).not.toHaveBeenCalled();
});

it("registers nothing when the user switched push off", async () => {
  savePushOff(true);
  await render(<PushGate />);
  await waitFor(() => expect(notifications.setBadgeCountAsync).toHaveBeenCalled());
  expect(notifications.getExpoPushTokenAsync).not.toHaveBeenCalled();
  expect(registerDevice).not.toHaveBeenCalled();
});

it("opens the chat when a reply is tapped", async () => {
  await render(<PushGate />);
  await act(async () => tap(responseFor(reply)));
  expect(router.push).toHaveBeenCalledWith(`/chat/${SESSION}`);
});

it("opens Home when the tapped notification is another account's", async () => {
  jest.mocked(currentUserID).mockReturnValue("user-2");
  await render(<PushGate />);
  await act(async () => tap(responseFor(reply)));
  expect(router.navigate).toHaveBeenCalledWith("/");
  expect(router.push).not.toHaveBeenCalled();
});

it("opens the tapped notification that launched the app", async () => {
  notifications.getLastNotificationResponse.mockReturnValue(responseFor(reply));
  await render(<PushGate />);
  expect(router.push).toHaveBeenCalledWith(`/chat/${SESSION}`);
  expect(notifications.clearLastNotificationResponse).toHaveBeenCalled();
});

it("registers again when the token rolls", async () => {
  await render(<PushGate />);
  await waitFor(() => expect(registerDevice).toHaveBeenCalledTimes(1));
  await act(async () => rollToken({ type: "ios", data: "rolled" }));
  await waitFor(() => expect(registerDevice).toHaveBeenCalledTimes(2));
  expect(notifications.getExpoPushTokenAsync).toHaveBeenLastCalledWith(
    expect.objectContaining({ devicePushToken: { type: "ios", data: "rolled" } }),
  );
});

it("clears the badge when the app comes to the foreground", async () => {
  await render(<PushGate />);
  await waitFor(() => expect(notifications.setBadgeCountAsync).toHaveBeenCalledTimes(1));
  await act(async () => foreground());
  expect(notifications.setBadgeCountAsync).toHaveBeenCalledTimes(2);
  expect(notifications.setBadgeCountAsync).toHaveBeenLastCalledWith(0);
  await waitFor(() => expect(registerDevice).toHaveBeenCalledTimes(2));
});
