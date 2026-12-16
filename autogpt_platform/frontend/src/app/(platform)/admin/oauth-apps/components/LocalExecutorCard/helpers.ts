import type { RegistrationCheck } from "@/app/api/__generated__/models/registrationCheck";

export type ExecutorState = "ready" | "noted" | "unregistered" | "problems";

export function getExecutorState(check: RegistrationCheck): ExecutorState {
  if (!check.registered) return "unregistered";
  if ((check.problems ?? []).length > 0) return "problems";
  if ((check.notes ?? []).length > 0) return "noted";
  return "ready";
}

export const STATE_BADGE = {
  ready: { variant: "success", label: "Ready" },
  noted: { variant: "warning", label: "Check the notes" },
  unregistered: { variant: "warning", label: "Not registered" },
  problems: { variant: "error", label: "Can't sign in" },
} as const;
