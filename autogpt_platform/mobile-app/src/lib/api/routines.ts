import { apiRequest } from "./client";

/** The fields of `ExpertRoutine` (backend/api/features/experts/models.py) the app reads. */
export interface Routine {
  id: string;
  title: string;
  prompt: string;
  /** Five-field crons in the owner's time zone; empty for a one-off. */
  crons: string[];
  /** A one-off's time; null for one that repeats. */
  run_at: string | null;
  /** Questions to answer, in chat, before a proposal can run. */
  asks: string[];
  enabled: boolean;
  /** The owner has set it up, so its questions are answered. */
  customized: boolean;
}

export type RoutineRunStatus = "running" | "succeeded" | "failed";

/** `RoutineRun` in backend/copilot/scheduled_chats/run_log.py. */
export interface RoutineRun {
  turn_id: string;
  status: RoutineRunStatus;
  /** Why it failed, or what it went ahead without. */
  reason: string | null;
  session_id: string | null;
  started_at: string;
  ended_at: string | null;
}

export const routineKeys = {
  list: (expertID: string) => ["experts", expertID, "routines"] as const,
  runs: (expertID: string, routineID: string) =>
    ["experts", expertID, "routines", routineID, "runs"] as const,
};

function routinesPath(expertID: string, route = "") {
  return `/api/experts/${encodeURIComponent(expertID)}/routines${route}`;
}

function routinePath(expertID: string, routineID: string, route = "") {
  return routinesPath(expertID, `/${encodeURIComponent(routineID)}${route}`);
}

export function listRoutines(expertID: string) {
  return apiRequest<Routine[]>(routinesPath(expertID));
}

/** A 409 means it has questions to answer in chat first; a 400 that it can't run as it is. */
export function enableRoutine(expertID: string, routineID: string) {
  return apiRequest<Routine>(routinePath(expertID, routineID, "/enable"), {
    method: "POST",
  });
}

export function disableRoutine(expertID: string, routineID: string) {
  return apiRequest<Routine>(routinePath(expertID, routineID, "/disable"), {
    method: "POST",
  });
}

/** A 503 is safe to try again. */
export function deleteRoutine(expertID: string, routineID: string) {
  return apiRequest<void>(routinePath(expertID, routineID), { method: "DELETE" });
}

/** Newest first. */
export function listRoutineRuns(expertID: string, routineID: string) {
  return apiRequest<RoutineRun[]>(routinePath(expertID, routineID, "/runs"));
}
