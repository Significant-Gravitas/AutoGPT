import { useCopilotUIStore } from "./store";

/** For what the page mounts beside the chat's host: whether the open chat is a run
 *  of a routine, or can still turn out to be one. */
export function useMayBeRoutineRun(sessionId: string | null) {
  const chatThatIsNoRun = useCopilotUIStore((state) => state.chatThatIsNoRun);
  return !!sessionId && sessionId !== chatThatIsNoRun;
}
