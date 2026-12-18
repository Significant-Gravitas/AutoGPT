import { apiRequest } from "./client";

/** `ScheduledChatCadence` in backend/copilot/scheduled_chats/cadence_service.py. */
export interface ScheduledChatCadence {
  schedule_key: string;
  title: string;
  /** How often it runs now, in words, when that can be said. */
  current: string | null;
  timezone: string;
  /** Least drastic first; empty when it already runs once a week or less. */
  options: { cron: string; label: string }[];
}

/** `PausedScheduledChat` in backend/copilot/scheduled_chats/service.py. */
export interface PausedScheduledChat {
  /** The routine's id, or the follow-up's schedule id. */
  schedule_key: string;
  /** "Paused: can't use Twitter", and so on. */
  summary: string;
}

export const scheduledChatKeys = {
  paused: ["schedules", "followups", "paused"] as const,
  cadence: (scheduleKey: string) => ["schedules", "followups", scheduleKey, "cadence"] as const,
};

function followupPath(scheduleKey: string, route: string) {
  return `/api/schedules/followups/${encodeURIComponent(scheduleKey)}/${route}`;
}

/** Scheduled chats and routines that stopped after failing the same way. */
export function listPausedScheduledChats() {
  return apiRequest<PausedScheduledChat[]>("/api/schedules/followups/paused");
}

/** A 404 means it was not paused; a 503 is safe to try again. */
export function resumeScheduledChat(scheduleKey: string) {
  return apiRequest<{ resumed: boolean }>(followupPath(scheduleKey, "resume"), {
    method: "POST",
  });
}

/** A 404 means no cadence to change; a 409 that it is paused. */
export function getCadence(scheduleKey: string) {
  return apiRequest<ScheduledChatCadence>(followupPath(scheduleKey, "cadence"));
}

/** `cron` must be one of the offered options; anything else is a 400. */
export function setCadence(scheduleKey: string, cron: string) {
  return apiRequest<ScheduledChatCadence>(followupPath(scheduleKey, "cadence"), {
    method: "POST",
    body: { cron },
  });
}
