import * as Notifications from "expo-notifications";
import { AndroidImportance } from "expo-notifications";
import { Platform } from "react-native";

import { showsInForeground } from "./pushHelpers";

let chatOnScreen: string | null = null;

/** The path of the chat on screen, or null; the chat screen sets it while focused. */
export function setForegroundPathname(pathname: string | null) {
  chatOnScreen = pathname;
}

export function foregroundPathname() {
  return chatOnScreen ?? "";
}

if (Platform.OS !== "web") {
  Notifications.setNotificationHandler({
    async handleNotification(notification) {
      const show = showsInForeground(
        notification.request.content.data,
        foregroundPathname(),
      );
      return {
        shouldShowBanner: show,
        shouldShowList: show,
        shouldPlaySound: show,
        shouldSetBadge: true,
      };
    },
  });
}

export async function setUpChannels() {
  await Notifications.setNotificationChannelAsync("reply", {
    name: "Replies",
    importance: AndroidImportance.DEFAULT,
  });
  await Notifications.setNotificationChannelAsync("needs_you", {
    name: "Needs you",
    importance: AndroidImportance.HIGH,
  });
}
