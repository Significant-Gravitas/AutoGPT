import type { RegistrationCheck } from "@/app/api/__generated__/models/registrationCheck";

export type ExecutorState = "ready" | "unregistered" | "problems";

export function getExecutorState(check: RegistrationCheck): ExecutorState {
  if (!check.registered) return "unregistered";
  if ((check.problems ?? []).length > 0) return "problems";
  return "ready";
}

export const STATE_BADGE = {
  ready: { variant: "success", label: "Ready" },
  unregistered: { variant: "warning", label: "Not registered" },
  problems: { variant: "error", label: "Can't sign in" },
} as const;
