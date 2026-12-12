import { ApiError } from "@/lib/autogpt-server-api/helpers";

/** What the desktop-start toast says: why, when the server refused the start.
 *  With tasks on, it names the computer, never the sandbox. */
export function desktopStartFailure(error: unknown, tasksOn = false): string {
  if (error instanceof ApiError && error.status === 429) return error.message;
  return tasksOn
    ? "The computer did not start. Try again in a moment."
    : "The sandbox did not come up. Try again in a moment.";
}
