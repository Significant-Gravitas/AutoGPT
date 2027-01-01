import Constants from "expo-constants";
import * as Device from "expo-device";
import * as Notifications from "expo-notifications";
import { Platform } from "react-native";

import { resumeTaskActivities } from "@/features/taskActivity/taskActivity";
import { registerDevice, removeDevice } from "@/lib/api/push";

import { setUpChannels } from "./pushSetup";
import {
  isPushOff,
  isRemovalPending,
  savePushOff,
  saveRemovalPending,
  saveShowPreviews,
  showPreviews,
} from "./pushState";

export type PushStatus = "on" | "off" | "denied" | "unavailable";

interface RegisterOptions {
  prompt: boolean;
  /** A token the system just rolled; fetching it again would fire the roll event again. */
  devicePushToken?: Notifications.DevicePushToken;
}

// Every request to the server about this phone runs here, one after another,
// and reads the user's choices only when its turn comes, so the last choice
// made is the last one the server stores.
let queue: Promise<unknown> = Promise.resolve();
// Counts the user's turn-offs, so a registration that was waiting when one
// happened can tell, and leave the off choice and its removal in place.
let timesTurnedOff = 0;

function inTurn<T>(task: () => Promise<T>) {
  const run = queue.then(task, task);
  queue = run.catch(() => undefined);
  return run;
}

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
export async function registerForPush(options: RegisterOptions): Promise<PushStatus> {
  if (!canPush()) return "unavailable";
  return inTurn(() => register(options));
}

/** Never throws: the switch is saved off even when the server can't be told,
 * and the removal is tried again on each launch and return to the app. */
export async function turnPushOff() {
  timesTurnedOff += 1;
  savePushOff(true);
  if (!canPush()) return;
  saveRemovalPending(true);
  await inTurn(removeThisPhone);
}

/** Saves the previews choice and tells the server. Returns false, with the
 * old choice back in place, when the server could not be told. */
export async function updatePreviews(isOn: boolean) {
  const isSaved = await savePreviews(isOn);
  // The lock screen's running tasks follow the same choice.
  if (isSaved) resumeTaskActivities();
  return isSaved;
}

async function savePreviews(isOn: boolean) {
  if (!canPush()) {
    saveShowPreviews(isOn);
    return true;
  }
  return inTurn(async () => {
    const before = showPreviews();
    saveShowPreviews(isOn);
    if (isPushOff()) return true;
    try {
      const permission = await Notifications.getPermissionsAsync();
      if (!permission.granted) return true;
      await sendRegistration();
      return true;
    } catch {
      saveShowPreviews(before);
      return false;
    }
  });
}

async function register({ prompt, devicePushToken }: RegisterOptions): Promise<PushStatus> {
  if (!prompt && isPushOff()) {
    if (isRemovalPending()) await removeThisPhone();
    return "off";
  }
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
    await sendRegistration(devicePushToken);
  } catch {
    return "off";
  }
  // Turned off while this ran: the removal queued behind it undoes it.
  if (timesTurnedOff !== turnedOffBefore) return "off";
  if (prompt) {
    savePushOff(false);
    saveRemovalPending(false);
  }
  return "on";
}

async function sendRegistration(devicePushToken?: Notifications.DevicePushToken) {
  await registerDevice({
    expo_push_token: await expoPushToken(devicePushToken),
    platform: Platform.OS === "ios" ? "ios" : "android",
    app_version: Constants.expoConfig?.version ?? null,
    show_previews: showPreviews(),
  });
}

async function removeThisPhone() {
  try {
    await removeDevice(await expoPushToken());
    saveRemovalPending(false);
  } catch {
    // Still pending: the next launch or return to the app tries again.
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
