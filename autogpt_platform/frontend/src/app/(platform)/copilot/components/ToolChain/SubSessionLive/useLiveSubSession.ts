"use client";

import {
  getGetV2GetSessionQueryKey,
  useGetV2GetSession,
} from "@/app/api/__generated__/endpoints/chat/chat";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { useEffect, useState } from "react";
import { useCopilotTenantScope } from "../../../CopilotTenantScopeContext";
import { isSessionPending } from "../subSessionStatus";

export const POLL_MS = 3000;
// Live polling stops after this long on screen — a marathon sub-session is
// better followed via its "Open sub-session" link than by pinging the API
// every few seconds indefinitely. The card keeps its last snapshot.
export const POLL_CAP_MS = 5 * 60_000;

/** The polled sub-session plus the two states that used to render as
 *  nothing at all: a failed fetch, and the poll cap expiring while the run
 *  is still live. Both stop the polling, so both have to be visible —
 *  otherwise a dead card is indistinguishable from a working one. */
export function useLiveSubSession(
  subSessionId: string,
  active: boolean,
  background = false,
) {
  const scope = useCopilotTenantScope();
  // Background work records its outcome durably, so its card follows it to
  // the end; only a foreground delegation gives up after the cap.
  const [isCapped, setIsCapped] = useState(false);
  useEffect(
    function stopPollingAfterCap() {
      if (!active || background) return;
      const timer = setTimeout(() => setIsCapped(true), POLL_CAP_MS);
      return () => clearTimeout(timer);
    },
    [active, background],
  );
  const { data, isError } = useGetV2GetSession(subSessionId, undefined, {
    query: {
      enabled: active && !!subSessionId,
      queryKey: getTeamScopedQueryKey(
        getGetV2GetSessionQueryKey(subSessionId),
        scope.organizationId,
        scope.teamId,
      ),
      refetchInterval: (query) => {
        if (query.state.status === "error" || isCapped) return false;
        const raw = query.state.data;
        const polled = raw && raw.status === 200 ? raw.data : null;
        return !polled || isSessionPending(polled, background)
          ? POLL_MS
          : false;
      },
      select: (res) => (res.status === 200 ? res.data : null),
    },
    request: getTenantRequestInit(scope.organizationId, scope.teamId),
  });
  const session = data ?? null;
  return {
    session,
    isError,
    // A capped poll on a finished session is not "paused" — the last
    // snapshot IS the final answer, so there is nothing left to watch.
    isPaused: isCapped && (!session || isSessionPending(session, background)),
  };
}
