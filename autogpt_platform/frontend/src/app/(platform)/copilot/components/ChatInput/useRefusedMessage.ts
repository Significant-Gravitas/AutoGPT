import { useLayoutEffect } from "react";
import { showBox } from "../../helpers/backInComposer";
import { useCopilotUIStore, type RefusedMessage } from "../../store";

interface Args {
  sessionId: string | null;
  inputId: string;
  putBack: (message: RefusedMessage) => void;
}

/** Takes back a message of the box's own chat that didn't go out. */
export function useRefusedMessage({ sessionId, inputId, putBack }: Args) {
  const refused = useCopilotUIStore((state) =>
    sessionId ? state.refusedMessages?.[sessionId] : undefined,
  );
  const takeRefused = useCopilotUIStore((state) => state.takeRefused);

  useLayoutEffect(
    () => (sessionId ? showBox(sessionId, inputId) : undefined),
    [sessionId, inputId],
  );

  // Drawn in the same commit, so no key can be typed into the old text.
  useLayoutEffect(() => {
    if (!sessionId || !refused) return;
    takeRefused(sessionId);
    putBack(refused);
  }, [sessionId, refused, takeRefused, putBack]);
}
