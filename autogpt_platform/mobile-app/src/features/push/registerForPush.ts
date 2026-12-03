import Constants from "expo-constants";
import * as Device from "expo-device";
import * as Notifications from "expo-notifications";
import { Platform } from "react-native";

import { registerDevice, removeDevice } from "@/lib/api/push";

import { setUpChannels } from "./pushSetup";
import { isPushOff, savePushOff, showPreviews } from "./pushState";

export type PushStatus = "on" | "off" | "denied" | "unavailable";

interface RegisterOptions {
  prompt: boolean;
  /** A token the system just rolled; fetching it again would fire the roll event again. */
  devicePushToken?: Notifications.DevicePushToken;
}

let timesTurnedOff = 0;

export async function pushStatus(): Promise<PushStatus> {
  if (!canPush()) return "unavailable";
  try {
    const permission = await Notifications.getPermissionsAsync();
    if (permission.status === "denied") return "denied";
    return permission.granted && !isPushOff() ? "on" : "off";
  } catch {
    return "off";
  }
}

/** Never throws. With `prompt` false it asks nothing and respects the user's switch. */
export async function registerForPush({
  prompt,
  devicePushToken,
}: RegisterOptions): Promise<PushStatus> {
  if (!canPush()) return "unavailable";
  if (!prompt && isPushOff()) return "off";
  const turnedOffBefore = timesTurnedOff;
  try {
    // Android 13 shows the permission prompt only once a channel exists.
    await setUpChannels();
    let permission = await Notifications.getPermissionsAsync();
    if (!permission.granted && prompt && permission.canAskAgain) {
      permission = await Notifications.requestPermissionsAsync();
    }
    if (!permission.granted) {
      return permission.status === "denied" ? "denied" : "off";
    }
    const token = await expoPushToken(devicePushToken);
    await registerDevice({
      expo_push_token: token,
      platform: Platform.OS === "ios" ? "ios" : "android",
      app_version: Constants.expoConfig?.version ?? null,
      show_previews: showPreviews(),
    });
    // Turned off while this registration was in flight: its removal may have
    // reached the server first.
    if (timesTurnedOff !== turnedOffBefore) {
      await removeDevice(token);
      return "off";
    }
  } catch {
    return "off";
  }
  if (prompt) savePushOff(false);
  return "on";
}

/** Never throws: the switch is saved off even when the server can't be told. */
export async function turnPushOff() {
  timesTurnedOff += 1;
  savePushOff(true);
  if (!canPush()) return;
  try {
    await removeDevice(await expoPushToken());
  } catch {
    // The server drops the token once Expo reports it dead.
  }
}

function canPush() {
  if (!Device.isDevice || Platform.OS === "web") return false;
  return Platform.OS !== "android" || hasFirebaseConfig();
}

function hasFirebaseConfig() {
  return Boolean(Constants.expoConfig?.android?.googleServicesFile);
}

async function expoPushToken(devicePushToken?: Notifications.DevicePushToken) {
  const token = await Notifications.getExpoPushTokenAsync({
    projectId: Constants.expoConfig?.extra?.eas?.projectId,
    devicePushToken,
  });
  return token.data;
}
