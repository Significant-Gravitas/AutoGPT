import { useBackendAPI } from "@/lib/autogpt-server-api/context";
import { useEffect } from "react";

import { StoppedTurnRecovery } from "./stoppedTurnRecovery";
import type { TurnRuntime } from "./stream/turnRuntime";

/**
 * The chat can run turns in another tab or on another device, which this
 * tab never streams. The server says over the live connection when any turn
 * in the chat ends, so an idle chat reads itself again then, and once that
 * connection is back, since an end said while it was down is not said again.
 * After a Stop, it keeps reading until the stopped turn's saved rows are
 * read (`StoppedTurnRecovery`). It only listens: something else in the app
 * has to open the live connection, and without it the push never comes.
 */
export function useRereadOnTurnEnd(runtime: TurnRuntime | null) {
  const api = useBackendAPI();

  useEffect(() => {
    if (!runtime) return;
    const chat = runtime;
    const recovery = new StoppedTurnRecovery(chat);
    const detachMessage = api.onWebSocketMessage(
      "notification",
      (notification) => recovery.onNotification(notification),
    );
    const detachReconnect = api.onWebSocketReconnect(() => chat.rereadIfIdle());
    return () => {
      recovery.dispose();
      detachMessage();
      detachReconnect();
    };
  }, [api, runtime]);
}
