import { ApiError } from "@/lib/autogpt-server-api/helpers";

// The refusals the server words for the person: a plan that doesn't allow it
// (402), an organization they can't act in (403), too many sandboxes (429).
const SAYS_WHY = [402, 403, 429];

/** What the desktop-start toast says: why, when the server refused the start.
 *  With tasks on, it names the computer, never the sandbox. */
export function desktopStartFailure(error: unknown, tasksOn = false): string {
  if (error instanceof ApiError && SAYS_WHY.includes(error.status)) {
    return error.message;
  }
  return tasksOn
    ? "The computer did not start. Try again in a moment."
    : "The sandbox did not come up. Try again in a moment.";
}
