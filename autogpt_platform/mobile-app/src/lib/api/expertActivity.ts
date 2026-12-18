import { apiRequest } from "./client";
import type { AutopilotMode } from "./expertManage";

/** `ExpertRunStatus` in backend/api/features/experts/models.py. */
export type ExpertRunStatus =
  | "incomplete"
  | "queued"
  | "running"
  | "completed"
  | "terminated"
  | "failed"
  | "review";

/** The fields of `ExpertRun` the panel reads. */
export interface ExpertRun {
  execution_id: string;
  agent_name: string;
  status: ExpertRunStatus;
  started_at: string | null;
  ended_at: string | null;
}

/** `SandboxSummary` in backend/copilot/computer.py. */
export interface SandboxSummary {
  sandbox_id: string;
  state: "running" | "paused";
  started_at: string;
}

/** The fields of `ComputerInfo` the panel reads. */
export interface ComputerInfo {
  e2b_active: boolean;
  box: SandboxSummary | null;
  screen_on: boolean;
}

/** `DesktopStream` in backend/blocks/desktop/_api.py. `url` is an owner-bound link. */
export interface DesktopStream {
  kind: "desktop_stream";
  url: string;
  sandbox_id: string;
}

/**
 * The fields both `GraphExecutionJobInfo` and `CopilotTurnJobInfo` share.
 * `next_run_time` is "" for a paused job or a one-off that already fired.
 */
export interface ScheduleInfo {
  id: string;
  name: string;
  next_run_time: string;
  expert_id?: string | null;
  /** Set on a follow-up that is one fire time of a routine. */
  routine_id?: string | null;
  /** The zone the job's times are kept in, fixed when it was set up. */
  timezone?: string;
}

/** The fields of the full `Expert` from `GET /experts/{id}` the app reads. */
export interface ExpertDetail {
  id: string;
  name: string;
  identity: string;
  voice_preferences: string;
  boundaries: string;
  /** Effective cap in credits, 100 to the dollar. Null means there is no cap. */
  weekly_budget: number | null;
  weekly_spend: number;
  autopilot_mode: AutopilotMode | null;
  source_template_id: string | null;
  schedules_paused_at: string | null;
  workflows: { schedule_id: string | null }[];
}

export const expertActivityKeys = {
  detail: (expertID: string) => ["experts", expertID, "detail"] as const,
  runs: (expertID: string) => ["experts", expertID, "runs"] as const,
  computer: (expertID: string) => ["experts", expertID, "computer"] as const,
  graphSchedules: ["schedules", "graphs"] as const,
  followupSchedules: ["schedules", "followups"] as const,
};

export function getExpertDetail(expertID: string) {
  return apiRequest<ExpertDetail>(`/api/experts/${encodeURIComponent(expertID)}`);
}

export function listExpertRuns(expertID: string) {
  return apiRequest<ExpertRun[]>(
    `/api/experts/${encodeURIComponent(expertID)}/runs`,
  );
}

/** Read-only: lists the box without waking it. */
export function getExpertComputer(expertID: string) {
  return apiRequest<ComputerInfo>(
    `/api/experts/${encodeURIComponent(expertID)}/computer`,
  );
}

/** `DesktopPreviewStream` in backend/api/features/desktop_preview.py. */
export interface DesktopPreviewStream {
  url: string;
}

/**
 * The live stream an owner-bound link leads to. The viewer opens it without
 * a bearer, so the app's token never reaches the stream's host. `token` is
 * still URL-encoded, as it was in the link.
 */
export function getDesktopPreviewStream(token: string) {
  return apiRequest<DesktopPreviewStream>(`/api/desktop-preview/stream?token=${token}`);
}

/**
 * Turns the screen on, or hands back the stream of one already on. Wakes a
 * paused box and charges its running time, so only call it on a tap.
 */
export function startExpertDesktop(expertID: string) {
  return apiRequest<DesktopStream>(
    `/api/experts/${encodeURIComponent(expertID)}/computer/desktop`,
    { method: "POST" },
  );
}

/** Workflow schedules, paused ones included. */
export function listGraphSchedules() {
  return apiRequest<ScheduleInfo[]>("/api/schedules");
}

/** Scheduled chats: an expert's routines fire as these. */
export function listFollowupSchedules() {
  return apiRequest<ScheduleInfo[]>("/api/schedules/followups");
}

/** Undoes the expert-wide pause; `routines.ts` switches one routine on or off. */
export function resumeExpertSchedules(expertID: string) {
  return apiRequest<ExpertDetail>(
    `/api/experts/${encodeURIComponent(expertID)}/schedules/resume`,
    { method: "POST" },
  );
}
