import { act, cleanup, render, waitFor } from "@testing-library/react-native";
import Constants from "expo-constants";
import * as Notifications from "expo-notifications";
import { router } from "expo-router";
import { AppState, Platform } from "react-native";

import { refreshHomeWidget } from "@/features/homeWidget/homeWidget";
import { registerDevice, removeDevice } from "@/lib/api/push";
import { currentUserID } from "@/lib/auth/nativeSession";

import { PushGate } from "../PushGate";
import { isPushOff, savePushOff, saveShowPreviews, showPreviews } from "../pushState";
import {
  pushStatus,
  registerForPush,
  turnPushOff,
  updatePreviews,
} from "../registerForPush";

const SESSION = "0b6f3c1e-5d2a-4c8b-9f1e-2a3b4c5d6e7f";
const TOKEN = "ExponentPushToken[phone]";

const mockStore = new Map<string, string>();
let mockStoreFails = false;

jest.mock("expo-secure-store", () => ({
  getItem: (key: string) => mockStore.get(key) ?? null,
  setItem: (key: string, value: string) => {
    if (mockStoreFails) throw new Error("keychain locked");
    mockStore.set(key, value);
  },
}));
jest.mock("expo-device", () => ({ isDevice: true }));
jest.mock("expo-constants", () => ({
  expoConfig: {
    version: "0.3.0",
    extra: { eas: { projectId: "project" } },
    android: {},
  },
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
  addNotificationReceivedListener: jest.fn(() => ({ remove: jest.fn() })),
  getLastNotificationResponse: jest.fn(),
  clearLastNotificationResponse: jest.fn(),
}));
jest.mock("@/lib/api/push", () => ({
  registerDevice: jest.fn(async () => undefined),
  removeDevice: jest.fn(async () => undefined),
}));
jest.mock("@/lib/auth/nativeSession", () => ({ currentUserID: jest.fn() }));
jest.mock("@/features/homeWidget/homeWidget", () => ({ refreshHomeWidget: jest.fn() }));

const notifications = jest.mocked(Notifications);
const foregroundHandler = notifications.setNotificationHandler.mock.calls[0][0]!;
const androidConfig = Constants.expoConfig!.android!;

let tap: (response: Notifications.NotificationResponse) => void;
let rollToken: (token: Notifications.DevicePushToken) => void;
let foreground: () => void;

function responseFor(data: Record<string, unknown>, identifier = "push-1") {
  return {
    notification: { request: { identifier, content: { data } } },
  } as unknown as Notifications.NotificationResponse;
}

function notificationFor(data: Record<string, unknown>) {
  return responseFor(data).notification;
}

async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

const reply = {
  kind: "reply",
  href: `/copilot?sessionId=${SESSION}`,
  account: "user-1",
};

beforeEach(() => {
  mockStore.clear();
  mockStoreFails = false;
  delete androidConfig.googleServicesFile;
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
  await settle();
  expect(notifications.getPermissionsAsync).toHaveBeenCalled();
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

it("opens a cold-launch tap once when it also reaches the listener", async () => {
  const launch = responseFor(reply, "launch-1");
  notifications.getLastNotificationResponse.mockReturnValue(launch);
  await render(<PushGate />);
  await act(async () => tap(launch));
  expect(router.push).toHaveBeenCalledTimes(1);

  await act(async () => tap(responseFor(reply, "later-2")));
  expect(router.push).toHaveBeenCalledTimes(2);
});

it("brings the home-screen widget up to date when a push arrives or the app comes back", async () => {
  await render(<PushGate />);
  jest.mocked(refreshHomeWidget).mockClear();
  const arrive = notifications.addNotificationReceivedListener.mock.calls[0][0];
  await act(async () => arrive(notificationFor(reply)));
  expect(refreshHomeWidget).toHaveBeenCalledTimes(1);

  await act(async () => foreground());
  expect(refreshHomeWidget).toHaveBeenCalledTimes(2);
});

function holdNextRegistration() {
  let finish: () => void = () => {};
  jest.mocked(registerDevice).mockReturnValueOnce(
    new Promise((resolve) => {
      finish = () => resolve(undefined);
    }),
  );
  return () => finish();
}

it("takes the phone off the server when push is turned off mid-registration", async () => {
  const finishRegistering = holdNextRegistration();
  await render(<PushGate />);
  await waitFor(() => expect(registerDevice).toHaveBeenCalledTimes(1));

  let turnedOff: Promise<void> = Promise.resolve();
  await act(async () => {
    turnedOff = turnPushOff();
  });
  expect(isPushOff()).toBe(true);
  expect(removeDevice).not.toHaveBeenCalled();
  await act(async () => {
    finishRegistering();
    await turnedOff;
  });

  expect(removeDevice).toHaveBeenCalledTimes(1);
  expect(removeDevice).toHaveBeenLastCalledWith(TOKEN);
  expect(
    jest.mocked(removeDevice).mock.invocationCallOrder[0],
  ).toBeGreaterThan(jest.mocked(registerDevice).mock.invocationCallOrder[0]);
});

it("keeps push off when it is turned off while turning it on", async () => {
  savePushOff(true);
  const finishRegistering = holdNextRegistration();
  let turnedOn: Promise<unknown> = Promise.resolve();
  await act(async () => {
    turnedOn = registerForPush({ prompt: true });
  });
  await waitFor(() => expect(registerDevice).toHaveBeenCalledTimes(1));

  jest.mocked(removeDevice).mockRejectedValueOnce(new Error("offline"));
  let turnedOff: Promise<void> = Promise.resolve();
  await act(async () => {
    turnedOff = turnPushOff();
  });
  await act(async () => {
    finishRegistering();
    await turnedOn;
    await turnedOff;
  });

  await expect(turnedOn).resolves.toBe("off");
  expect(isPushOff()).toBe(true);
  expect(removeDevice).toHaveBeenCalledTimes(1);

  await render(<PushGate />);
  await waitFor(() => expect(removeDevice).toHaveBeenCalledTimes(2));
  expect(registerDevice).toHaveBeenCalledTimes(1);
});

it("tries the removal again on return to the app when turning off failed", async () => {
  savePushOff(true);
  jest.mocked(removeDevice).mockRejectedValueOnce(new Error("offline"));
  await act(async () => turnPushOff());
  expect(removeDevice).toHaveBeenCalledTimes(1);

  await render(<PushGate />);
  await waitFor(() => expect(removeDevice).toHaveBeenCalledTimes(2));
  expect(removeDevice).toHaveBeenLastCalledWith(TOKEN);

  await act(async () => foreground());
  await settle();
  expect(removeDevice).toHaveBeenCalledTimes(2);
  expect(registerDevice).not.toHaveBeenCalled();
});

it("keeps a previews change made while a refresh is in flight", async () => {
  const finishRegistering = holdNextRegistration();
  await render(<PushGate />);
  await waitFor(() => expect(registerDevice).toHaveBeenCalledTimes(1));

  let saved: Promise<boolean> = Promise.resolve(true);
  await act(async () => {
    saved = updatePreviews(false);
  });
  await act(async () => {
    finishRegistering();
    await saved;
  });

  expect(registerDevice).toHaveBeenCalledTimes(2);
  expect(registerDevice).toHaveBeenLastCalledWith(
    expect.objectContaining({ show_previews: false }),
  );
  await expect(saved).resolves.toBe(true);
});

it("puts the previews choice back when the server can't be told", async () => {
  jest.mocked(registerDevice).mockRejectedValueOnce(new Error("offline"));

  await expect(updatePreviews(false)).resolves.toBe(false);

  expect(showPreviews()).toBe(true);
});

it("holds choices the phone's store refuses to save", async () => {
  mockStoreFails = true;
  saveShowPreviews(false);
  savePushOff(true);

  expect(showPreviews()).toBe(false);
  expect(isPushOff()).toBe(true);
  await render(<PushGate />);
  await settle();
  expect(registerDevice).not.toHaveBeenCalled();

  mockStoreFails = false;
  saveShowPreviews(true);
  savePushOff(false);
});

it("hides another account's push while the app is open", async () => {
  const own = await foregroundHandler.handleNotification(notificationFor(reply));
  expect(own).toMatchObject({ shouldShowBanner: true, shouldShowList: true, shouldPlaySound: true });

  jest.mocked(currentUserID).mockReturnValue("user-2");
  const other = await foregroundHandler.handleNotification(notificationFor(reply));
  expect(other).toMatchObject({
    shouldShowBanner: false,
    shouldShowList: false,
    shouldPlaySound: false,
  });

  jest.mocked(currentUserID).mockReturnValue(null);
  const signedOut = await foregroundHandler.handleNotification(notificationFor(reply));
  expect(signedOut).toMatchObject({ shouldShowBanner: false, shouldShowList: false });
});

it("offers no push on Android until Firebase is set up", async () => {
  jest.replaceProperty(Platform, "OS", "android");
  await expect(pushStatus()).resolves.toBe("unavailable");
  await render(<PushGate />);
  await settle();
  expect(notifications.getPermissionsAsync).not.toHaveBeenCalled();
  expect(notifications.requestPermissionsAsync).not.toHaveBeenCalled();
  expect(registerDevice).not.toHaveBeenCalled();
});

it("registers on Android once Firebase is set up", async () => {
  jest.replaceProperty(Platform, "OS", "android");
  androidConfig.googleServicesFile = "./google-services.json";
  await expect(pushStatus()).resolves.toBe("on");
  await render(<PushGate />);
  await waitFor(() => expect(registerDevice).toHaveBeenCalledTimes(1));
  expect(registerDevice).toHaveBeenCalledWith(
    expect.objectContaining({ platform: "android", expo_push_token: TOKEN }),
  );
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
