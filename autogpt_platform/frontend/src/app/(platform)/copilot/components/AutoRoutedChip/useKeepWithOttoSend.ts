import { useEffect } from "react";
import { useCopilotUIStore } from "../../store";
import type { SendOptions } from "../../useSendMessage";

interface Args {
  /** This host is a new chat with Otto: no session yet, no expert picked. */
  canSend: boolean;
  onSend: (
    message: string,
    files: undefined,
    workspaceFiles: undefined,
    metadata: undefined,
    options: SendOptions,
  ) => Promise<unknown>;
}

/** Sends the message "Keep it with Otto" moved, from the new chat with Otto
 *  it was moved to, without routing it back to the expert. */
export function useKeepWithOttoSend({ canSend, onSend }: Args) {
  const message = useCopilotUIStore((s) => s.keepWithOttoMessage);

  useEffect(() => {
    if (!canSend || message === null) return;
    const { setKeepWithOttoMessage, restoreDraft } =
      useCopilotUIStore.getState();
    setKeepWithOttoMessage(null);
    // A failed send goes back into this composer beside whatever the user
    // already typed there, never in place of it.
    void onSend(message, undefined, undefined, undefined, {
      autoRoute: false,
    }).catch(() => restoreDraft(message));
  }, [canSend, message, onSend]);
}
