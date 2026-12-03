import * as Notifications from "expo-notifications";
import { router } from "expo-router";
import { AppState } from "react-native";

import { openLinkTarget } from "@/features/home/openHomeLink";
import { currentUserID } from "@/lib/auth/nativeSession";
import { useMountEffect } from "@/lib/useMountEffect";

import { pushTarget } from "./pushHelpers";
import { registerForPush } from "./registerForPush";

/** Keeps this phone registered and opens what was tapped. Renders nothing. */
export function PushGate() {
  useMountEffect(() => {
    refresh();
    const appState = AppState.addEventListener("change", (state) => {
      if (state === "active") refresh();
    });
    const tokens = Notifications.addPushTokenListener((devicePushToken) => {
      void registerForPush({ prompt: false, devicePushToken });
    });
    const taps = Notifications.addNotificationResponseReceivedListener(openTapped);
    const launch = Notifications.getLastNotificationResponse();
    if (launch) openTapped(launch);
    return () => {
      appState.remove();
      tokens.remove();
      taps.remove();
    };
  });
  return null;
}

// The newest registration owns a token, so the phone in hand keeps reclaiming its own.
function refresh() {
  Notifications.setBadgeCountAsync(0).catch(() => undefined);
  void registerForPush({ prompt: false });
}

function openTapped(response: Notifications.NotificationResponse) {
  // Handled once: the next mount, after signing in again, must not reopen it.
  Notifications.clearLastNotificationResponse();
  const target = pushTarget(response.notification.request.content.data, currentUserID());
  if (target.kind === "home") {
    router.navigate("/");
  } else {
    openLinkTarget(target);
  }
}
