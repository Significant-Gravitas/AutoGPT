import { apiRequest } from "./client";

/** `LiveActivityRequest` in backend/api/features/push/model.py. */
export interface LiveActivityRegistration {
  activity_id: string;
  session_id: string;
  push_token: string;
  show_previews: boolean;
  /** How long ago the phone started the activity, in seconds. */
  started_seconds_ago: number;
}

export function registerLiveActivity(activity: LiveActivityRegistration) {
  return apiRequest<void>("/api/push/live-activities", {
    method: "POST",
    body: {
      activity_id: activity.activity_id,
      session_id: activity.session_id,
      push_token: activity.push_token,
      show_previews: activity.show_previews,
      started_seconds_ago: activity.started_seconds_ago,
    },
  });
}

export function removeLiveActivity(activityID: string) {
  return apiRequest<void>("/api/push/live-activities", {
    method: "DELETE",
    body: { activity_id: activityID },
  });
}
