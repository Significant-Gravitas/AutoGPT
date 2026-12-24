"use client";

import { NotificationBannerCard } from "./components/NotificationBannerCard";
import { useNotificationBanner } from "./useNotificationBanner";

export function NotificationBanner() {
  const { isVisible, handleTurnOn, handleDismiss } = useNotificationBanner();

  if (!isVisible) return null;

  return (
    <NotificationBannerCard onTurnOn={handleTurnOn} onDismiss={handleDismiss} />
  );
}
