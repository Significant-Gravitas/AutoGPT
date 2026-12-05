import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import type { Query } from "@tanstack/react-query";

const TRY_AGAIN = "Something went wrong on our side. Try again in a moment.";

interface Failure {
  title: string;
  description: string;
}

function busy(owner: string) {
  return `${owner} is in the middle of a step. Try again when it's done.`;
}

function repeats(owner: string) {
  return `It repeats on a schedule, so it stays with ${owner}.`;
}

/** Runs a task action and says in plain words when it could not be done.
 *  Its answer, or null when it failed. */
export async function attempt<T>(
  action: () => Promise<T>,
  failure: (error: unknown) => Failure,
): Promise<T | null> {
  try {
    return await action();
  } catch (error) {
    toast({ ...failure(error), variant: "destructive" });
    return null;
  }
}

/** Every task read: each chat's list, a task's log and Home's feed. */
export function isTaskQuery(query: Query) {
  return String(query.queryKey[0]).startsWith("/api/tasks/");
}

/** Why a task could not be given to someone else, in plain words. The
 *  server refuses a move while a step runs and for a task that repeats on
 *  a schedule; it says why it refused anything else. */
export function reassignErrorText(error: unknown, view: TaskView) {
  const owner = view.expert?.name || "its Expert";
  if (!(error instanceof ApiError)) return TRY_AGAIN;
  if (error.status === 404)
    return "That task or teammate is no longer here. Reload the chat to see where things stand.";
  if (error.status !== 409) return TRY_AGAIN;
  const said = error.message.trim();
  if (/schedule/i.test(said)) return repeats(owner);
  if (/current step/i.test(said)) return busy(owner);
  if (said) return said;
  return view.status === "SCHEDULED" ? repeats(owner) : busy(owner);
}

/** Why another action on a task did not go through. */
export function actionErrorText(error: unknown) {
  if (error instanceof ApiError && error.status === 409 && error.message)
    return error.message;
  if (error instanceof ApiError && error.status === 404)
    return "That task is no longer here. Reload the chat to see where things stand.";
  return TRY_AGAIN;
}
