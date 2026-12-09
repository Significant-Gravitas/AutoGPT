import { useEffect } from "react";
import { useCopilotUIStore } from "../../store";

interface Args {
  /** This host is a new chat with Otto: no session yet, no expert picked. */
  canSend: boolean;
  onSend: (message: string) => Promise<unknown>;
}

/** Sends the message "Keep it with Otto" moved, from the new chat with Otto
 *  it was moved to, without routing it back to the expert. */
export function useKeepWithOttoSend({ canSend, onSend }: Args) {
  const message = useCopilotUIStore((s) => s.keepWithOttoMessage);

  useEffect(() => {
    if (!canSend || message === null) return;
    const { setKeepWithOttoMessage, setSkipAutoRouteFor, setInitialPrompt } =
      useCopilotUIStore.getState();
    setKeepWithOttoMessage(null);
    setSkipAutoRouteFor(message);
    void onSend(message).catch(() => setInitialPrompt(message));
  }, [canSend, message, onSend]);
}
