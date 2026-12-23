import { apiRequest } from "./client";

/** `ExpertNotificationSettings` in backend/api/features/experts/notification_routes.py. */
export interface ExpertNotificationSettings {
  enabled: boolean;
}

export const expertNotificationKeys = {
  settings: (expertID: string) => ["experts", expertID, "notifications"] as const,
};

function notificationsPath(expertID: string) {
  return `/api/experts/${encodeURIComponent(expertID)}/notifications`;
}

export function getExpertNotifications(expertID: string) {
  return apiRequest<ExpertNotificationSettings>(notificationsPath(expertID));
}

export function setExpertNotifications(expertID: string, enabled: boolean) {
  return apiRequest<ExpertNotificationSettings>(notificationsPath(expertID), {
    method: "PUT",
    body: { enabled },
  });
}
