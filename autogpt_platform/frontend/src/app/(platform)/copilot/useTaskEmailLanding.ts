import { useEffect, useRef } from "react";
import { recordTaskEmailOpened } from "@/app/api/__generated__/endpoints/tasks/tasks";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import {
  readTaskEmailLanding,
  rememberTaskEmailChat,
} from "./taskEmailLanding";

/** Arriving from a link in Otto's task email: record the open once, drop
 *  the email's marks from the address (the task's card hash put back if
 *  signing in lost it) and remember the chat for this tab. Tasks off, the
 *  address is left as it is. */
export function useTaskEmailLanding() {
  const tasksOn = useGetFlag(Flag.EXPERT_TASKS) === true;
  const handled = useRef(false);

  useEffect(() => {
    if (!tasksOn || handled.current) return;
    const landing = readTaskEmailLanding(window.location.href);
    if (!landing) return;
    handled.current = true;
    window.history.replaceState(null, "", landing.cleanUrl);
    if (landing.hashRestored)
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    const opened = landing.opened;
    if (!opened) return;
    if (landing.sessionId)
      rememberTaskEmailChat(landing.sessionId, opened.email_id);
    // Analytics only: a failure changes nothing on the page.
    void recordTaskEmailOpened(opened).catch(() => undefined);
  }, [tasksOn]);
}
