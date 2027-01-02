import { Expert } from "@/app/api/__generated__/models/expert";

// A select item cannot have an empty value.
export const NO_WORKFLOW = "none";

export function workflowOptions(workflows: Expert["workflows"]) {
  return [
    { value: NO_WORKFLOW, label: "None" },
    // One with no library agent has nothing to run, and the API refuses it.
    ...workflows
      .filter((workflow) => workflow.library_agent_id)
      .map((workflow) => ({
        value: workflow.id,
        label: workflow.name ?? "Untitled workflow",
      })),
  ];
}

export function browserTimezone(): string {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  } catch {
    return "UTC";
  }
}

export function timezoneOptions(current: string): string[] {
  let zones: string[] = [];
  try {
    zones = Intl.supportedValuesOf("timeZone");
  } catch {
    zones = [];
  }
  const all = new Set<string>(["UTC", ...zones]);
  all.add(current);
  return Array.from(all).sort();
}

// "HH:MM" to minutes after midnight, and back. Empty means not set.
export function timeToMinutes(text: string): number | null {
  const match = /^(\d{1,2}):(\d{2})$/.exec(text.trim());
  if (!match) return null;
  const hours = Number(match[1]);
  const minutes = Number(match[2]);
  if (hours > 23 || minutes > 59) return null;
  return hours * 60 + minutes;
}

export function minutesToTime(minutes: number | null | undefined): string {
  if (minutes == null) return "";
  const h = String(Math.floor(minutes / 60)).padStart(2, "0");
  const m = String(minutes % 60).padStart(2, "0");
  return `${h}:${m}`;
}

export function parseWhole(text: string): number | null {
  const trimmed = text.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  return Number(trimmed);
}
