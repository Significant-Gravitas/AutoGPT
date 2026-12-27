import {
  readPermission,
  subscribeToPermission,
} from "@/components/layout/NotificationSettings/helpers";
import { useNotificationSettings } from "@/components/layout/NotificationSettings/useNotificationSettings";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useSyncExternalStore } from "react";
import { useCopilotUIStore } from "../../store";
import { isBannerVisible } from "./helpers";

function hiddenOnServer() {
  return "unsupported" as const;
}

export function useNotificationBanner() {
  const { isNotificationsEnabled, toggleNotifications } =
    useNotificationSettings();
  const isDismissed = useCopilotUIStore((s) => s.isNotificationBannerDismissed);
  const dismissNotificationBanner = useCopilotUIStore(
    (s) => s.dismissNotificationBanner,
  );
  // Live, so granting permission from settings in another tab hides this one
  // when the user comes back. Hidden on the server and while hydrating.
  const permission = useSyncExternalStore(
    subscribeToPermission,
    readPermission,
    hiddenOnServer,
  );

  const isVisible = isBannerVisible(permission, {
    isNotificationBannerDismissed: isDismissed,
    isNotificationsEnabled,
  });

  // The banner disappears with the focused button, so say it worked.
  async function handleTurnOn() {
    await toggleNotifications();
    if (useCopilotUIStore.getState().isNotificationsEnabled) {
      toast({
        title: "Notifications are on",
        description: "We'll let you know when Otto or your experts finish.",
      });
    }
  }

  return {
    isVisible,
    handleTurnOn,
    handleDismiss: dismissNotificationBanner,
  };
}
