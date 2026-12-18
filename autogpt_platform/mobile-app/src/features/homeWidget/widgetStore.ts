import { ExtensionStorage } from "@bacons/apple-targets";
import * as SecureStore from "expo-secure-store";
import { Platform } from "react-native";
import { requestWidgetUpdate } from "react-native-android-widget";

import { ANDROID_WIDGETS, androidWidget } from "./android/HomeWidgets";
import { readWidgetSnapshot } from "./snapshot";

// iPhone: the App Group the widget extension shares with the app
// (targets/widget/HomeWidget.swift reads the same key). Android: the app's
// own encrypted SharedPreferences, read back by the widget's background task.
export const APP_GROUP = "group.co.agpt.autogpt.app";
export const SNAPSHOT_KEY = "home-widget-snapshot";

const appGroup = new ExtensionStorage(APP_GROUP);
// Counts Android snapshots written, so a sign-out delete that settles after
// the next sign-in's snapshot doesn't blank it. Only a write that succeeds
// counts: one the key store refuses leaves the delete to finish its cleanup.
let androidSaves = 0;

/** Saves the snapshot, or removes it with null, and redraws the widgets. */
export function saveWidgetSnapshot(json: string | null) {
  if (Platform.OS === "ios") {
    appGroup.set(SNAPSHOT_KEY, json ?? undefined);
    ExtensionStorage.reloadWidget();
    return;
  }
  if (Platform.OS !== "android") return;
  if (json) {
    SecureStore.setItem(SNAPSHOT_KEY, json);
    androidSaves++;
    drawAndroidWidgets(json);
  } else {
    const save = androidSaves;
    SecureStore.deleteItemAsync(SNAPSHOT_KEY)
      .catch(() => {
        if (save === androidSaves) retireAndroidSnapshot();
      })
      .finally(() => {
        if (save === androidSaves) drawAndroidWidgets(null);
      });
  }
}

// A snapshot that can't be removed is overwritten with one that reads back as
// nothing, so a later timed redraw can't show the account that signed out.
function retireAndroidSnapshot() {
  try {
    SecureStore.setItem(SNAPSHOT_KEY, "{}");
  } catch {
    // The key store refuses writes as well as deletes; reads fail the same way.
  }
}

export async function loadAndroidSnapshot() {
  try {
    return readWidgetSnapshot(await SecureStore.getItemAsync(SNAPSHOT_KEY));
  } catch {
    return null;
  }
}

function drawAndroidWidgets(json: string | null) {
  const snapshot = readWidgetSnapshot(json);
  for (const widgetName of ANDROID_WIDGETS) {
    requestWidgetUpdate({
      widgetName,
      renderWidget: (info) => androidWidget(widgetName, snapshot, info.height),
    }).catch(() => undefined);
  }
}
