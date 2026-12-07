import {
  File02Icon,
  Folder01Icon,
  GridViewIcon,
  Image01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import type { ToolUIPart, UIMessage } from "ai";
import { asObject, str } from "../ToolChain/resultHelpers";
import {
  getAgentDisplayName,
  withToolDisplayNames,
} from "../../helpers/toolDisplay";

export interface SessionRun {
  executionId: string;
  /** Null without a resolved name; the row looks up libraryAgentId when present. */
  name: string | null;
  libraryAgentId: string | null;
  /** The run's workflow graph; with the execution id it opens the run. */
  graphId: string | null;
  status: string | null;
  /** Only the waited (synchronous) envelope carries one — a fire-and-forget
   *  run answers before the executor has stamped a start time. */
  startedAt: string | null;
  href: string | null;
}

export interface SessionSchedule {
  scheduleId: string;
  name: string;
  nextRunTime: string | null;
  isRecurring: boolean;
  /** What actually fires: the follow-up prompt, or the agent being run. Only
   *  the tool input has it — the created-schedule envelope is id + time. */
  detail: string | null;
  cron: string | null;
  timezone: string | null;
}

/** The schedule's line about what it fires, unless it only says the title
 *  again ("Runs Weekly report" under "Weekly report"). */
export function getScheduleDetail(schedule: SessionSchedule): string | null {
  const { detail, name } = schedule;
  if (!detail) return null;
  const normalised = detail.trim().toLowerCase();
  const title = name.trim().toLowerCase();
  if (normalised === title || normalised === `runs ${title}`) return null;
  return detail;
}

/** A started run (not one still waiting for its id) that names its
 *  workflow can be opened in the panel. */
export function canOpenSessionRun(run: SessionRun) {
  return run.href !== null && Boolean(run.graphId || run.libraryAgentId);
}

const RUN_TOOLS = new Set(["tool-run_agent", "tool-schedule_agent"]);

/**
 * Runs triggered and schedules created in this chat, mined from the session's
 * tool outputs — there is no session-scoped REST list for either, the chat
 * transcript is the source of truth.
 */
export function getSessionActivity(messages: UIMessage[]): {
  runs: SessionRun[];
  schedules: SessionSchedule[];
} {
  const runs = new Map<string, SessionRun>();
  const schedules = new Map<string, SessionSchedule>();
  const deletedScheduleIds = new Set<string>();

  for (const message of messages) {
    for (const part of withToolDisplayNames(message.parts)) {
      if (!part.type.startsWith("tool-")) continue;
      const output = asObject((part as { output?: unknown }).output);
      const toolInput = asObject((part as { input?: unknown }).input);

      // A waited run has no output until the agent finishes — surface it
      // from the tool input as an in-flight row so the card shows the run
      // while it executes.
      if (!output && RUN_TOOLS.has(part.type)) {
        const state = (part as { state?: string }).state;
        if (state !== "input-streaming" && state !== "input-available")
          continue;
        const input = toolInput;
        if (input && str(input, "cron", "schedule_name")) continue;
        const key =
          (part as { toolCallId?: string }).toolCallId ??
          `pending-${runs.size}`;
        runs.set(key, {
          executionId: key,
          name: getAgentDisplayName((part as ToolUIPart).title),
          libraryAgentId: input ? str(input, "library_agent_id") : null,
          graphId: null,
          status: "RUNNING",
          startedAt: null,
          href: null,
        });
        continue;
      }
      if (!output) continue;

      if (RUN_TOOLS.has(part.type)) {
        const name = getAgentDisplayName((part as ToolUIPart).title, output);
        // Async runs answer with an execution_started envelope
        // (execution_id at the top level); synchronous waited runs answer
        // with agent_output, nesting the id under `execution`.
        const execution = asObject(output.execution);
        const executionId =
          str(output, "execution_id") ??
          (execution ? str(execution, "execution_id") : null);
        const status =
          str(output, "status") ??
          (execution ? str(execution, "status") : null);
        const graphId = str(output, "graph_id", "agent_id");
        if (executionId) {
          // Agent schedules ride the same execution_started envelope with a
          // SCHEDULED status and the schedule id in execution_id.
          if (status === "SCHEDULED") {
            schedules.set(executionId, {
              scheduleId: executionId,
              name:
                (toolInput ? str(toolInput, "schedule_name") : null) ??
                name ??
                "Schedule",
              nextRunTime: str(output, "next_run_time"),
              isRecurring: true,
              detail: name ? `Runs ${name}` : null,
              cron: toolInput ? str(toolInput, "cron") : null,
              timezone: toolInput ? str(toolInput, "timezone") : null,
            });
          } else {
            runs.set(executionId, {
              executionId,
              name,
              libraryAgentId: str(output, "library_agent_id"),
              graphId,
              status,
              startedAt:
                str(output, "started_at") ??
                (execution ? str(execution, "started_at") : null),
              href:
                str(output, "library_agent_link") ??
                (graphId
                  ? `/library/agents/${graphId}?activeTab=runs&activeItem=${executionId}`
                  : null),
            });
          }
        }
      }

      const scheduleId = str(output, "schedule_id");
      if (output.type === "schedule_deleted" && scheduleId) {
        deletedScheduleIds.add(scheduleId);
        continue;
      }
      const isCreatedSchedule =
        output.type === "schedule_created" ||
        (part.type === "tool-schedule_followup" &&
          !!str(output, "next_run_time"));
      if (isCreatedSchedule && scheduleId) {
        const cron =
          str(output, "cron") ?? (toolInput ? str(toolInput, "cron") : null);
        schedules.set(scheduleId, {
          scheduleId,
          name:
            str(output, "name", "schedule_name", "graph_name") ??
            (part.type === "tool-schedule_followup" ? "Follow-up" : "Schedule"),
          nextRunTime: str(output, "next_run_time"),
          isRecurring: !!cron || output.is_recurring === true,
          // A follow-up's payload is the message it will send — the single
          // most useful thing to show, and only the input has it.
          detail:
            str(output, "message") ??
            (toolInput ? str(toolInput, "message", "prompt") : null),
          cron,
          timezone: toolInput ? str(toolInput, "timezone") : null,
        });
      }
    }
  }

  for (const id of deletedScheduleIds) schedules.delete(id);

  // Newest first — later messages sit later in the transcript.
  return {
    runs: [...runs.values()].reverse(),
    schedules: [...schedules.values()].reverse(),
  };
}

export interface SessionUsage {
  /** Services a tool call in this chat reached, by provider slug. */
  providers: string[];
  /** Skills read in this chat, by name. */
  skills: string[];
}

/**
 * The services and skills this chat's work leaned on, mined from its tool
 * calls like the runs and schedules above: a call names its provider in its
 * input or its result, and a skill is used by reading it.
 */
export function getSessionUsage(messages: UIMessage[]): SessionUsage {
  const providers = new Set<string>();
  const skills = new Set<string>();

  for (const message of messages) {
    for (const part of message.parts) {
      if (!part.type.startsWith("tool-")) continue;
      const input = asObject((part as { input?: unknown }).input);
      const output = asObject((part as { output?: unknown }).output);
      for (const source of [input, output]) {
        const provider = source ? str(source, "provider") : null;
        if (provider) providers.add(provider.trim().toLowerCase());
      }
      if (part.type === "tool-read_skill") {
        const name = input ? str(input, "name") : null;
        if (name) skills.add(name);
      }
    }
  }

  return { providers: [...providers], skills: [...skills] };
}

export type FileKindFilterValue = "all" | "documents" | "media" | "other";

interface FileKindFilterOption {
  value: FileKindFilterValue;
  label: string;
  icon: IconSvgElement;
}

export const FILE_KIND_FILTERS: FileKindFilterOption[] = [
  { value: "all", label: "All", icon: GridViewIcon },
  { value: "documents", label: "Documents", icon: File02Icon },
  { value: "media", label: "Media", icon: Image01Icon },
  { value: "other", label: "Other", icon: Folder01Icon },
];

const DOCUMENT_MIME_TYPES = new Set([
  "application/pdf",
  "application/msword",
  "application/rtf",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
]);

/** Which filter chip a file falls under, judged by its MIME type. */
export function getFileKind(
  mimeType: string | null | undefined,
): Exclude<FileKindFilterValue, "all"> {
  const type = (mimeType ?? "").toLowerCase();
  if (/^(image|video|audio)\//.test(type)) return "media";
  if (type.startsWith("text/") || DOCUMENT_MIME_TYPES.has(type))
    return "documents";
  return "other";
}

export function matchesFileKind(
  mimeType: string | null | undefined,
  filter: FileKindFilterValue,
) {
  return filter === "all" || getFileKind(mimeType) === filter;
}
