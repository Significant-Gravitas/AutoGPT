import { useEffect } from "react";
import { useCopilotUIStore, type RefusedMessage } from "../../store";

interface Args {
  sessionId: string | null;
  /** Whether the box holds nothing, neither words nor files. */
  isFree: boolean;
  putBack: (message: RefusedMessage) => void;
}

/** Puts a message the server refused back in its own chat's box, whole. While
 *  the next one is being typed there, it waits until the box is free. */
export function useRefusedMessage({ sessionId, isFree, putBack }: Args) {
  const refused = useCopilotUIStore((state) =>
    sessionId ? state.refusedMessages?.[sessionId] : undefined,
  );
  const takeRefused = useCopilotUIStore((state) => state.takeRefused);

  useEffect(() => {
    if (!sessionId || !refused || !isFree) return;
    takeRefused(sessionId);
    putBack(refused);
  }, [sessionId, refused, isFree, takeRefused, putBack]);
}
