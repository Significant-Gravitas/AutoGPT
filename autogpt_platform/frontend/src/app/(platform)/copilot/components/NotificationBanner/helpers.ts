import {
  readPermission,
  type NotificationPermissionState,
} from "@/components/layout/NotificationSettings/helpers";
import { useCopilotUIStore } from "../../store";

interface BannerState {
  isNotificationBannerDismissed: boolean;
  isNotificationsEnabled: boolean;
}

/** Whether the chat asks to turn notifications on. The chat frame's inline
 *  script (`frameScript.ts`) repeats this before React has loaded. */
export function isBannerVisible(
  permission: NotificationPermissionState,
  { isNotificationBannerDismissed, isNotificationsEnabled }: BannerState,
) {
  // A granted permission with our switch off is a browser that allowed us
  // before our switch was ever turned on: one click turns it on.
  const canAsk = permission === "default" || permission === "granted";
  return canAsk && !isNotificationBannerDismissed && !isNotificationsEnabled;
}

export function readBannerVisible() {
  return isBannerVisible(readPermission(), useCopilotUIStore.getState());
}
