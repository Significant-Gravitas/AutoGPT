import { ReviewRequestSurface } from "@/app/api/__generated__/models/reviewRequestSurface";
import type { TaskEmailOpened } from "@/app/api/__generated__/models/taskEmailOpened";
import { taskCardId } from "./components/ChatTasks/helpers";

/** Otto's task email links into the app with `from=task_email`, the
 *  email's id, which of its links it was and the task (backend
 *  `copilot/tasks/card_link.py`). The task is in the query as well as in
 *  the `#task-<id>` hash because signing in loses the hash. The page records
 *  the open once and drops these marks; a chat opened this way remembers it
 *  for this tab, so answers given there say they came from the email. */

const SOURCE = "task_email";
const MARKS = ["from", "email", "task", "link"];
const CHAT_KEY_PREFIX = "task-email:";
const UUID_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const TASK_ID_MAX = 64;

export interface TaskEmailLanding {
  /** What to record; null when the marks are not ones the email writes. */
  opened: TaskEmailOpened | null;
  sessionId: string | null;
  /** The address without the marks, the task's hash put back if lost. */
  cleanUrl: string;
  hashRestored: boolean;
}

/** The landing *href* is, if it came from a task email. */
export function readTaskEmailLanding(href: string): TaskEmailLanding | null {
  const url = new URL(href);
  const params = url.searchParams;
  if (params.get("from") !== SOURCE) return null;
  const opened = toOpened(params);
  const taskId = opened?.task_id ?? null;
  MARKS.forEach((mark) => params.delete(mark));
  const hashRestored = Boolean(taskId && !url.hash);
  if (taskId && hashRestored) url.hash = encodeURIComponent(taskCardId(taskId));
  return {
    opened,
    sessionId: params.get("sessionId"),
    cleanUrl: `${url.pathname}${url.search}${url.hash}`,
    hashRestored,
  };
}

/** The chat was opened from a task email in this tab. */
export function rememberTaskEmailChat(sessionId: string, emailId: string) {
  try {
    window.sessionStorage.setItem(`${CHAT_KEY_PREFIX}${sessionId}`, emailId);
  } catch {
    // Without storage the answers there read as the chat's own.
  }
}

/** Where an answer given in the chat *sessionId* was given: "email" when
 *  this tab opened that chat from a task email, else "chat". */
export function chatAnswerSurface(
  sessionId: string | null | undefined,
): ReviewRequestSurface {
  const { chat, email } = ReviewRequestSurface;
  if (!sessionId) return chat;
  try {
    return window.sessionStorage.getItem(`${CHAT_KEY_PREFIX}${sessionId}`)
      ? email
      : chat;
  } catch {
    return chat;
  }
}

function toOpened(params: URLSearchParams): TaskEmailOpened | null {
  const emailId = params.get("email") ?? "";
  const link = params.get("link");
  const taskId = params.get("task");
  if (!UUID_RE.test(emailId)) return null;
  if (link !== "button" && link !== "task") return null;
  if (taskId !== null && (!taskId || taskId.length > TASK_ID_MAX)) return null;
  return taskId
    ? { email_id: emailId, task_id: taskId, link }
    : { email_id: emailId, link };
}
