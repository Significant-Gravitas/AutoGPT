import { useLayoutEffect } from "react";
import { useCopilotUIStore, type RefusedMessage } from "../../store";

interface Args {
  sessionId: string | null;
  /** Whether the box holds nothing, neither words nor files. */
  isFree: boolean;
  putBack: (message: RefusedMessage) => void;
}

/** Puts a message the server refused back in its own chat's box, whole. While
 *  the box holds another one, it waits until that is sent or cleared. */
export function useRefusedMessage({ sessionId, isFree, putBack }: Args) {
  const refused = useCopilotUIStore((state) =>
    sessionId ? state.refusedMessages?.[sessionId]?.[0] : undefined,
  );
  const takeRefused = useCopilotUIStore((state) => state.takeRefused);

  // The box fills in the same commit as the message leaves the store: until it
  // is drawn full, it would take the next one on top.
  useLayoutEffect(() => {
    if (!sessionId || !refused || !isFree) return;
    takeRefused(sessionId);
    putBack(refused);
  }, [sessionId, refused, isFree, takeRefused, putBack]);
}
