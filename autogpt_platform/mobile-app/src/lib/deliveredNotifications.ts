import * as Notifications from "expo-notifications";

/** Best-effort: the last account's notifications must not outlive its session. */
export function clearDeliveredNotifications() {
  Notifications.dismissAllNotificationsAsync().catch(() => undefined);
  Notifications.setBadgeCountAsync(0).catch(() => undefined);
}
