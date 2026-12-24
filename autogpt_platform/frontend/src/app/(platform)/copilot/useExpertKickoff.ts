import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";
import {
  getGetV2ListSessionsQueryKey,
  useGetV2ListChatTransports,
  useGetV2ListSessions,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { useEffect, useRef, useState } from "react";
import {
  clearKickoffPending,
  getKickoffStatus,
  markKickoffDone,
  markKickoffPending,
  withKickoffLock,
  type KickoffAttemptToken,
} from "./expertKickoff";
import { latestExpertSessionParams } from "./expertSessionQuery";
import { useReadEveryRender } from "@/hooks/useReadEveryRender";

interface Args {
  organizationId?: string | null;
  userId: string | null;
  expertId: string | null;
  kickoff: boolean;
  sessionId: string | null;
  sessionExpertId: string | null;
  hasPersistedExpertHistory: boolean | null;
  kickoffAttemptToken: KickoffAttemptToken | null;
  isClientThreadEmpty: boolean;
  onAdoptSession: (sessionId: string) => void;
  onKickoff: (
    expertId: string,
    attemptToken: KickoffAttemptToken,
  ) => Promise<void>;
  onSettled: () => void;
}

export function useExpertKickoff({
  organizationId,
  userId,
  expertId,
  kickoff,
  sessionId,
  sessionExpertId,
  hasPersistedExpertHistory,
  kickoffAttemptToken,
  isClientThreadEmpty,
  onAdoptSession,
  onKickoff,
  onSettled,
}: Args) {
  const firedRef = useRef(false);
  const settledRef = useRef(false);
  const attemptTokenRef = useRef<KickoffAttemptToken | null>(null);
  const [failedKickoff, setFailedKickoff] = useState<{
    userId: string;
    expertId: string;
  } | null>(null);
  const isArmed = kickoff && !!userId && !!expertId;
  const wantsSession = isArmed && !sessionId && !!expertId;
  const kickoffStatus = useReadEveryRender(() =>
    userId && expertId ? getKickoffStatus(userId, expertId) : null,
  );
  const wantsCreatePath =
    wantsSession && !!userId && !!expertId && kickoffStatus === "idle";

  const transportsScope = useOrgConnectionScope("transports", organizationId);
  const sessionsQuery = useGetV2ListSessions(
    latestExpertSessionParams(expertId),
    {
      request: transportsScope.request,
      query: {
        queryKey: [
          ...getGetV2ListSessionsQueryKey(latestExpertSessionParams(expertId)),
          transportsScope.request.headers,
        ],
        enabled: transportsScope.ready && wantsSession,
        refetchOnWindowFocus: false,
        // A kickoff link opened again must find the chat the first visit
        // made, not the empty list cached from before it existed. The page
        // only arms this once the roster settles, after mount, so stale-now
        // is what makes enabling it fetch.
        staleTime: 0,
        refetchInterval:
          wantsSession && userId && expertId && kickoffStatus === "pending"
            ? 1_000
            : false,
      },
    },
  );
  const transportsQuery = useGetV2ListChatTransports({
    request: transportsScope.request,
    query: {
      queryKey: transportsScope.queryKey,
      enabled: transportsScope.ready && wantsCreatePath,
    },
  });

  const onKickoffRef = useRef(onKickoff);
  const onAdoptSessionRef = useRef(onAdoptSession);
  const onSettledRef = useRef(onSettled);

  useEffect(() => {
    onKickoffRef.current = onKickoff;
    onAdoptSessionRef.current = onAdoptSession;
    onSettledRef.current = onSettled;
  }, [onAdoptSession, onKickoff, onSettled]);

  useEffect(() => {
    firedRef.current = false;
    settledRef.current = false;
    attemptTokenRef.current = null;
  }, [expertId, userId]);

  useEffect(() => {
    if (kickoffAttemptToken) attemptTokenRef.current = kickoffAttemptToken;
  }, [kickoffAttemptToken]);

  const [settleKickoff] = useState(() => () => {
    if (settledRef.current) return;
    settledRef.current = true;
    onSettledRef.current();
  });

  const [fireKickoff] = useState(
    () =>
      async (
        ownerId: string,
        id: string,
        attemptToken: KickoffAttemptToken,
      ) => {
        try {
          await onKickoffRef.current(id, attemptToken);
        } catch {
          clearKickoffPending(ownerId, id, attemptToken);
          firedRef.current = false;
          setFailedKickoff({ userId: ownerId, expertId: id });
          settleKickoff();
        }
      },
  );

  const [beginKickoff] = useState(() => (ownerId: string, id: string) => {
    if (firedRef.current) return;
    firedRef.current = true;
    void withKickoffLock(ownerId, id, async () => {
      if (getKickoffStatus(ownerId, id) !== "idle") {
        firedRef.current = false;
        return;
      }
      const attemptToken = markKickoffPending(ownerId, id);
      attemptTokenRef.current = attemptToken;
      await fireKickoff(ownerId, id, attemptToken);
    }).catch(() => {
      firedRef.current = false;
      setFailedKickoff({ userId: ownerId, expertId: id });
      settleKickoff();
    });
  });

  // A finished kickoff never runs again, but its link still has to open the
  // chat it made: settling clears the param, and the adoption below with it,
  // so read the expert's chats first.
  const isListingSessions = wantsSession && sessionsQuery.isFetching;
  useEffect(() => {
    if (!isArmed || !userId || !expertId) return;
    if (getKickoffStatus(userId, expertId) !== "done") return;
    if (isListingSessions) return;
    settleKickoff();
  }, [expertId, isArmed, isListingSessions, settleKickoff, userId]);

  useEffect(() => {
    if (!isArmed || !userId || !expertId || sessionId) return;
    const sessions =
      sessionsQuery.data?.status === 200
        ? sessionsQuery.data.data.sessions
        : null;
    if (sessions !== null && sessions.length > 0) {
      onAdoptSessionRef.current(sessions[0].id);
      return;
    }
    if (sessions === null && !sessionsQuery.isError) return;
    // An empty list being re-read may be the one cached before the
    // expert's first chat: wait for the answer before starting another.
    if (sessionsQuery.isFetching) return;
    if (getKickoffStatus(userId, expertId) !== "idle") return;
    if (transportsQuery.data?.status !== 200) return;
    beginKickoff(userId, expertId);
  }, [
    beginKickoff,
    expertId,
    isArmed,
    sessionId,
    sessionsQuery.data,
    sessionsQuery.isError,
    sessionsQuery.isFetching,
    transportsQuery.data,
    userId,
  ]);

  useEffect(() => {
    if (!isArmed || !userId || !expertId || !sessionId) return;
    if (sessionExpertId !== expertId || hasPersistedExpertHistory === null)
      return;

    if (hasPersistedExpertHistory) {
      const attemptToken = attemptTokenRef.current;
      if (attemptToken) {
        void withKickoffLock(userId, expertId, async () => {
          markKickoffDone(userId, expertId, attemptToken);
        }).catch(() => undefined);
      } else {
        void withKickoffLock(userId, expertId, async () => {
          if (getKickoffStatus(userId, expertId) !== "idle") return;
          const historyAttempt = markKickoffPending(userId, expertId);
          markKickoffDone(userId, expertId, historyAttempt);
        }).catch(() => undefined);
      }
      settleKickoff();
      return;
    }

    if (!isClientThreadEmpty) return;
    if (getKickoffStatus(userId, expertId) !== "idle") return;
    beginKickoff(userId, expertId);
  }, [
    beginKickoff,
    expertId,
    hasPersistedExpertHistory,
    isArmed,
    isClientThreadEmpty,
    sessionExpertId,
    sessionId,
    settleKickoff,
    userId,
  ]);

  return {
    isKickoffStarting:
      kickoff &&
      !!userId &&
      !!expertId &&
      !(
        failedKickoff?.userId === userId && failedKickoff.expertId === expertId
      ) &&
      kickoffStatus !== "done",
  };
}
