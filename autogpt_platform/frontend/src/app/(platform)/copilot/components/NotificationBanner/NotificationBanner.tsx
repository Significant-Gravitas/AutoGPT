"use client";

import { createIconComponent } from "@/components/atoms/Icon/Icon";
import { BellRingIcon } from "@hugeicons/core-free-icons";
import { HomeBar } from "../HomeBar/HomeBar";
import { useNotificationBanner } from "./useNotificationBanner";

// Alert's `icon` prop takes a component, not icon data.
const BellRing = createIconComponent(BellRingIcon);

export function NotificationBanner() {
  const { isVisible, handleTurnOn, handleDismiss } = useNotificationBanner();

  if (!isVisible) return null;

  return (
    <HomeBar
      icon={BellRing}
      action="Turn on notifications"
      onAction={handleTurnOn}
      dismissLabel="Dismiss"
      onDismiss={handleDismiss}
    >
      Get a notification when Otto or your experts finish, even when you switch
      tabs.
    </HomeBar>
  );
}
