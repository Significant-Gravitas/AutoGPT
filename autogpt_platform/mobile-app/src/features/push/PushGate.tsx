import * as Notifications from "expo-notifications";
import { router } from "expo-router";
import { AppState } from "react-native";

import { openLinkTarget } from "@/features/home/openHomeLink";
import { refreshHomeWidget } from "@/features/homeWidget/homeWidget";
import { currentUserID } from "@/lib/auth/nativeSession";
import { useMountEffect } from "@/lib/useMountEffect";

import { pushTarget } from "./pushHelpers";
import { registerForPush } from "./registerForPush";

export function PushGate() {
  useMountEffect(() => {
    refresh();
    const appState = AppState.addEventListener("change", (state) => {
      if (state === "active") refresh();
    });
    const tokens = Notifications.addPushTokenListener((devicePushToken) => {
      void registerForPush({ prompt: false, devicePushToken });
    });
    let lastOpened: string | null = null;
    function openOnce(response: Notifications.NotificationResponse) {
      const identifier = response.notification.request.identifier;
      if (identifier === lastOpened) return;
      lastOpened = identifier;
      openTapped(response);
    }
    const taps = Notifications.addNotificationResponseReceivedListener(openOnce);
    // A push means something changed, so the home-screen widget catches up.
    const arrivals = Notifications.addNotificationReceivedListener(refreshHomeWidget);
    const launch = Notifications.getLastNotificationResponse();
    if (launch) openOnce(launch);
    return () => {
      appState.remove();
      tokens.remove();
      taps.remove();
      arrivals.remove();
    };
  });
  return null;
}

function refresh() {
  Notifications.setBadgeCountAsync(0).catch(() => undefined);
  void registerForPush({ prompt: false });
  refreshHomeWidget();
}

function openTapped(response: Notifications.NotificationResponse) {
  Notifications.clearLastNotificationResponse();
  const target = pushTarget(response.notification.request.content.data, currentUserID());
  if (target.kind === "home") {
    router.navigate("/");
  } else {
    openLinkTarget(target);
  }
}
