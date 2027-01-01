import type { IconSvgElement } from "@hugeicons/react";

/** In the address: the tab the page opens on. */
export const TAB_PARAM = "tab";
export const COMPANY_WIDE_TAB = "company-wide";

export interface LibraryTab {
  id: string;
  title: string;
  icon: IconSvgElement;
}

/** Agent execution status — drives StatusBadge visuals & filtering. */
export type AgentStatus =
  | "running"
  | "error"
  | "listening"
  | "scheduled"
  | "idle";

/** Derived health bucket for quick triage. */
export type AgentHealth = "good" | "attention" | "stale";

/** Real-time metadata that powers the Intelligence Layer features. */
export interface AgentStatusInfo {
  status: AgentStatus;
  health: AgentHealth;
  /** 0-100 progress for currently running agents. */
  progress: number | null;
  totalRuns: number;
  lastRunAt: string | null;
  lastError: string | null;
  /** ID of the currently active execution (when status is "running"). */
  activeExecutionID: string | null;
  monthlySpend: number;
  nextScheduledRun: string | null;
  triggerType: string | null;
  /** The scheduler didn't answer, so "idle" may be a scheduled workflow. */
  scheduleUnknown?: boolean;
}

/** Fleet-wide aggregate counts used by the Briefing Panel stats grid. */
export interface FleetSummary {
  running: number;
  error: number;
  completed: number;
  listening: number;
  scheduled: number;
  idle: number;
  /** Total spend for the current calendar month, in cents. */
  monthlySpend: number;
  /** The scheduler didn't answer: the scheduled and idle counts are unknown. */
  schedulesUnknown?: boolean;
}

export type SitrepPriority =
  | "error"
  | "running"
  | "stale"
  | "warning"
  | "success"
  | "listening"
  | "scheduled"
  | "idle";

export interface SitrepItemData {
  id: string;
  agentID: string;
  agentName: string;
  agentImageUrl?: string | null;
  executionID?: string;
  organizationId: string | null;
  teamId: string | null;
  priority: SitrepPriority;
  message: string;
  /** Set while `message` is the "Running for …" clock: when the run started. */
  runningSince?: Date | string;
  status: AgentStatus;
}

/** Filter options for the agent filter dropdown. */
export type AgentStatusFilter =
  | "all"
  | "running"
  | "attention"
  | "completed"
  | "listening"
  | "scheduled"
  | "idle"
  | "healthy";
