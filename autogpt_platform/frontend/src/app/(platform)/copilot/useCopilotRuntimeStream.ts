import { getCopilotAuthHeaders, type CopilotTenantScope } from "./helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { getV2GetSession } from "@/app/api/__generated__/endpoints/chat/chat";
import { useReadEveryRender } from "@/hooks/useReadEveryRender";
import { getGetV2GetCopilotUsageQueryKey } from "@/app/api/__generated__/endpoints/chat/chat";
import { useQueryClient } from "@tanstack/react-query";
import type { UIMessage } from "ai";
import {
  useEffect,
  useInsertionEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";

import { handleStreamError } from "./copilotStreamErrorHandlers";
import { attachmentsOfMessage } from "./helpers/workspaceAttachments";
import { useCopilotStreamStore } from "./copilotStreamStore";
import {
  clearKickoffPending,
  getKickoffAttemptTokenFromMetadata,
  getKickoffExpertId,
  getKickoffExpertIdFromMetadata,
  withKickoffLock,
} from "./expertKickoff";
import {
  convertChatSessionMessagesToUiMessages,
  type TurnStatsMap,
} from "./helpers/convertChatSessionToUiMessages";
import { countAnswerTowardStarToast } from "./helpers/githubStarToast";
import {
  latestProviderFailure,
  parseProviderFailure,
  providerFailureFingerprint,
  type ProviderFailure,
} from "./providerFailure";
import { useCopilotUIStore, type CopilotLlmModel } from "./store";
import {
  createAssistantRunJoiner,
  createTailRenderer,
  statsOfAssistantRuns,
} from "./stream/renderTail";
import {
  getTurnRuntime,
  SendInFlightError,
  type RuntimePhase,
  type RuntimeSnapshot,
  type SendInput,
  type SessionView,
  type TurnRuntime,
} from "./stream/turnRuntime";
import type { PersistedRow } from "./stream/turnLog";
import { useCopilotStop } from "./useCopilotStop";
import { useRereadOnTurnEnd } from "./useRereadOnTurnEnd";

const NOTICE_TEXT = {
  "catching-up": "Catching up…",
  reconnecting: "Reconnecting…",
  offline: "Offline — waiting for the network…",
} as const;

const EMPTY_SNAPSHOT: RuntimeSnapshot = {
  segments: [],
  ownedFrom: null,
  phase: "idle",
  notice: null,
  error: null,
  stopped: false,
  probing: false,
};

interface Args {
  userId?: string | null;
  sessionId: string | null;
  sessionTenantScope?: CopilotTenantScope;
  /** The fresh session GET: its rows are the history above the runtime's tail. */
  sessionView: SessionView | null;
  hydratedMessages: UIMessage[] | undefined;
  rawSessionMessages?: unknown[];
  sessionAuthProvider?: string | null;
  sessionCredentialId?: string | null;
  /** A failed refetch still answers, with the last good `data`. */
  refetchSession: () => Promise<{ data?: unknown; isError: boolean }>;
  copilotModel: CopilotLlmModel | undefined;
}

/**
 * The chat stream on our own runtime: one connection per session, resumed
 * at a cursor, rendered from the rows the backend persists. Returns the same
 * shape as `useCopilotStream` so the page can take either.
 */
export function useCopilotRuntimeStream({
  userId = null,
  sessionId,
  sessionTenantScope,
  sessionView,
  hydratedMessages,
  rawSessionMessages,
  sessionAuthProvider = null,
  sessionCredentialId = null,
  refetchSession,
  copilotModel,
}: Args) {
  const queryClient = useQueryClient();
  const setInitialPrompt = useCopilotUIStore((s) => s.setInitialPrompt);
  const returnAttachments = useCopilotUIStore((s) => s.returnAttachments);
  const [rateLimitMessage, setRateLimitMessage] = useState<string | null>(null);
  const [platformLimitFailure, setPlatformLimitFailure] =
    useState<ProviderFailure | null>(null);
  const [providerLimit, setProviderLimit] = useState<ProviderFailure | null>(
    null,
  );
  const dismissedProviderFailureRef = useRef<{
    sessionId: string;
    fingerprint: string;
  } | null>(null);

  // Kept as a memo: getting a runtime bumps it in the registry and can
  // dispose an idle one, so it runs once per session.
  const runtime = useMemo(
    () =>
      sessionId && sessionTenantScope
        ? getTurnRuntime(sessionId, {
            headers: () => getCopilotAuthHeaders(sessionTenantScope),
            fetchSession: async () => {
              const response = await getV2GetSession(
                sessionId,
                undefined,
                getTenantRequestInit(
                  sessionTenantScope.organizationId,
                  sessionTenantScope.teamId,
                ),
              );
              return response.status === 200
                ? (response.data as SessionView)
                : null;
            },
          })
        : null,
    [sessionId, sessionTenantScope],
  );
  const snapshot = useSyncExternalStore(
    runtime?.subscribe ?? subscribeNothing,
    runtime?.getSnapshot ?? emptySnapshot,
    runtime?.getSnapshot ?? emptySnapshot,
  );
  useRereadOnTurnEnd(runtime);
  const isUserStoppingRef = useRef(snapshot.stopped);
  useInsertionEffect(() => {
    isUserStoppingRef.current = snapshot.stopped;
  });
  // The turn-end handler is bound before `messages` is built, below.
  const messagesRef = useRef<UIMessage[]>([]);

  function handleError(error: Error, rawFailure: unknown) {
    if (!sessionId) return;
    const coord = useCopilotStreamStore.getState().getCoord(sessionId);
    const kickoffExpertId = coord.lastSubmittedKickoffExpertId;
    const kickoffAttemptToken = coord.lastSubmittedKickoffAttemptToken;
    const clearRecovery = () =>
      useCopilotStreamStore.getState().updateCoord(sessionId, {
        lastSubmittedMessageText: null,
        lastSubmittedAttachments: [],
        lastSubmittedKickoffExpertId: null,
        lastSubmittedKickoffAttemptToken: null,
      });
    // The backend refuses a turn over our cap (429), without a plan (402) or
    // while another reply holds the chat (409) before persisting its prompt:
    // put it back in an empty composer, files included, and drop the bubble.
    function restoreUnsentSend() {
      const {
        lastSubmittedMessageText: text,
        lastSubmittedAttachments: files,
      } = coord;
      if (!text && files.length === 0) return;
      if (kickoffExpertId) clearRecovery();
      else if (isComposerEmpty()) {
        if (text) setInitialPrompt(text);
        returnAttachments(files);
        clearRecovery();
      }
      runtime?.dropUnsentUserRow();
    }
    handleStreamError({
      error,
      providerFailure: parseProviderFailure(rawFailure),
      onRateLimit: (message, limitFailure, origin) => {
        restoreUnsentSend();
        if (limitFailure && origin === "provider") {
          dismissedProviderFailureRef.current = null;
          setProviderLimit(limitFailure);
        } else {
          setPlatformLimitFailure(limitFailure ?? null);
          setRateLimitMessage(limitFailure?.message || message);
        }
      },
      onReconnect: () => runtime?.ensureConnected(),
      onPaywall: restoreUnsentSend,
      // A kickoff is no one's message to hand back; it keeps its old path.
      onConflict: kickoffExpertId ? undefined : restoreUnsentSend,
      isUserStoppingRef,
    });
    if (!kickoffExpertId) return;
    if (userId && kickoffAttemptToken) {
      void withKickoffLock(userId, kickoffExpertId, async () => {
        clearKickoffPending(userId, kickoffExpertId, kickoffAttemptToken);
      }).catch(() => undefined);
    }
    clearRecovery();
    runtime?.dropUnsentUserRow();
  }

  useEffect(() => {
    if (!runtime) return;
    return runtime.bind(
      {
        onError: handleError,
        onTurnEnd: ({ expired }) => {
          void queryClient.invalidateQueries({
            queryKey: getGetV2GetCopilotUsageQueryKey(),
          });
          // Only a finish the stream delivered counts: a failed turn ends here
          // too, and so does one whose stream went away first.
          if (!expired && runtime.getSnapshot().phase === "finished") {
            countAnswerTowardStarToast({ messages: messagesRef.current });
          }
        },
      },
      async () => {
        const read = await refetchSession();
        // The cached view is no news: the runtime reads again later.
        return read.isError ? null : viewOf(read.data);
      },
    );
  });

  // Before paint, so a running turn's seeded rows replace its history rows
  // in the same frame.
  useLayoutEffect(() => {
    if (runtime && sessionView) runtime.observe(sessionView);
  }, [runtime, sessionView]);

  // `wouldAttach` reads the runtime's own state, so this is read on every
  // render rather than cached on the runtime and view.
  const cut = useReadEveryRender(
    () => snapshot.ownedFrom ?? prospectiveCut(runtime, sessionView),
  );
  const history = useSessionHistory(sessionId, sessionView, cut);
  // These memos stay with the compiler on. The renderer and the joiner hold
  // the caches that keep a bubble's object, and so its key, for the life of
  // the mount, so each is created once (per session); and the page's effects
  // depend on the identity of `messages`.
  const renderTail = useMemo(
    () => createTailRenderer(sessionId ?? ""),
    [sessionId],
  );
  const tail = useMemo(() => renderTail(snapshot), [renderTail, snapshot]);
  const joinAssistantRuns = useMemo(() => createAssistantRunJoiner(), []);
  const messages = useMemo(
    () =>
      sessionId
        ? joinAssistantRuns([...history.messages, ...tail.messages])
        : [],
    [sessionId, joinAssistantRuns, history.messages, tail.messages],
  );
  useInsertionEffect(() => {
    messagesRef.current = messages;
  });
  // The side panel reads the chat from this snapshot (its files, runs and
  // schedules), as it does on the AI SDK path. An empty list is published
  // only after this mount published messages for the session (a refused
  // first send dropped its row): before history loads, an earlier visit's
  // snapshot stays.
  const publishedSessionRef = useRef<string | null>(null);
  useEffect(() => {
    if (!sessionId) return;
    if (messages.length === 0 && publishedSessionRef.current !== sessionId) {
      return;
    }
    publishedSessionRef.current = messages.length > 0 ? sessionId : null;
    useCopilotStreamStore.getState().setMessageSnapshot(sessionId, messages);
  }, [sessionId, messages]);
  const turnStats = withLatestUser(
    messages,
    statsOfAssistantRuns(
      [...history.messages, ...tail.messages],
      new Map([...history.stats, ...tail.stats]),
    ),
  );

  // What the duplicate-POST guard compares, and what a refused send restores.
  function recordSubmitted(text: string, message: SendInput | UIMessage) {
    if (!sessionId) return;
    useCopilotStreamStore.getState().updateCoord(sessionId, {
      lastSubmittedMessageText: text,
      lastSubmittedAttachments: attachmentsOfMessage(message),
      lastSubmittedKickoffExpertId: getKickoffExpertIdFromMetadata(
        message.metadata,
      ),
      lastSubmittedKickoffAttemptToken: getKickoffAttemptTokenFromMetadata(
        message.metadata,
      ),
    });
  }

  async function sendMessage(input: SendInput) {
    if (!runtime || !sessionId) return;
    // Refused before the recovery text changes: it is still the text of the
    // send in flight, which a 429 or 402 puts back in the composer.
    if (runtime.isPostPending()) throw new SendInFlightError();
    recordSubmitted("text" in input ? input.text : textOf(input), input);
    await runtime.send(input, copilotModel);
  }

  // The message no check could confirm goes out again under its first id.
  function resendUnconfirmed() {
    if (!runtime || !sessionId) return false;
    const message = runtime.resendUnconfirmed(copilotModel);
    if (!message) return false;
    recordSubmitted(textOf(message), message);
    return true;
  }

  const stop = useCopilotStop({
    sessionId,
    sessionTenantScope,
    stopStream: () => runtime?.stop(),
    isUserStoppingRef,
    setIsUserStopping: () => {},
  });

  // A failure the chat is still sitting on survives a reload: the backend
  // persisted its envelope onto the marker row.
  useEffect(() => {
    setProviderLimit(null);
    dismissedProviderFailureRef.current = null;
  }, [sessionId]);

  useEffect(() => {
    if (!sessionId || !rawSessionMessages?.length) return;
    const latest = latestProviderFailure(
      rawSessionMessages,
      sessionAuthProvider
        ? {
            authProvider: sessionAuthProvider,
            credentialId: sessionCredentialId,
          }
        : null,
    );
    // The dialog answers a spent quota, as on the live path. Reopening it for
    // an expired login or a refused prompt would tell the user they hit a
    // limit they never hit.
    const historical = latest?.kind === "usage_limit" ? latest : null;
    const dismissed = dismissedProviderFailureRef.current;
    if (
      historical &&
      dismissed?.sessionId === sessionId &&
      dismissed.fingerprint === providerFailureFingerprint(historical)
    ) {
      return;
    }
    setProviderLimit((current) => current ?? historical);
  }, [rawSessionMessages, sessionAuthProvider, sessionCredentialId, sessionId]);

  useEffect(() => {
    if (!sessionId || !hydratedMessages) return;
    const kickoffExpertId = useCopilotStreamStore
      .getState()
      .getCoord(sessionId).lastSubmittedKickoffExpertId;
    if (!kickoffExpertId) return;
    if (
      !hydratedMessages.some((m) => getKickoffExpertId(m) === kickoffExpertId)
    )
      return;
    useCopilotStreamStore.getState().updateCoord(sessionId, {
      lastSubmittedMessageText: null,
      lastSubmittedKickoffExpertId: null,
      lastSubmittedKickoffAttemptToken: null,
    });
  }, [hydratedMessages, sessionId]);

  const notice = snapshot.notice;
  return {
    followBackendTurn: () => runtime?.followBackendTurn(),
    messages,
    appendLocalUserRows: (entries: readonly { id: string; text: string }[]) =>
      runtime?.appendLocalUserRows(entries),
    /** Follow-ups drained into the running turns, for the chip strip. */
    drainedCount: drainedRowCount(snapshot),
    sendMessage,
    resendUnconfirmed,
    stop,
    status: chatStatus(snapshot.phase),
    error: snapshot.error ?? undefined,
    // The runtime never locks the composer: a send while it resumes is queued.
    isReconnecting: false,
    isFinishProbing: snapshot.probing,
    isRestoringActiveSession: notice !== null,
    restoreStatusMessage: notice ? NOTICE_TEXT[notice] : null,
    isSyncing: false,
    isUserStoppingRef,
    isUserStopping: snapshot.stopped,
    turnStats,
    oldestSequence: history.oldestSequence,
    rateLimitMessage,
    platformLimitFailure,
    providerLimit,
    dismissProviderLimit: () => {
      if (sessionId && providerLimit) {
        dismissedProviderFailureRef.current = {
          sessionId,
          fingerprint: providerFailureFingerprint(providerLimit),
        };
      }
      setProviderLimit(null);
    },
    dismissRateLimit: () => {
      setRateLimitMessage(null);
      setPlatformLimitFailure(null);
    },
  };
}

/**
 * The rows above the runtime's tail, from every view this mount has seen:
 * the session GET returns a sliding window, and a long turn slides it past
 * rows the user already has on screen.
 */
function useSessionHistory(
  sessionId: string | null,
  view: SessionView | null,
  cut: number | null,
) {
  const [retained, setRetained] = useState(() => ({
    view: null as SessionView | null,
    rows: new Map<number, PersistedRow>(),
  }));
  let retainedRows = retained.rows;
  if (retained.view !== view) {
    retainedRows = retainRows(retained.rows, view);
    setRetained({ view, rows: retainedRows });
  }
  // Kept as a memo with the compiler on: `messages` heads the list the page's
  // effects depend on.
  return useMemo(() => {
    const rows = [...retainedRows.values()]
      .filter((row) => cut === null || (row.sequence ?? 0) < cut)
      .sort((a, b) => (a.sequence ?? 0) - (b.sequence ?? 0));
    const converted = sessionId
      ? convertChatSessionMessagesToUiMessages(sessionId, rows, {
          isComplete: !view?.active_stream,
        })
      : { messages: [], stats: new Map() as TurnStatsMap };
    return {
      messages: converted.messages,
      stats: converted.stats,
      oldestSequence: rows[0]?.sequence ?? null,
    };
  }, [sessionId, view, cut, retainedRows]);
}

function retainRows(
  retained: ReadonlyMap<number, PersistedRow>,
  view: SessionView | null,
) {
  const next = new Map(retained);
  for (const raw of view?.messages ?? []) {
    const row = raw as PersistedRow;
    if (typeof row.sequence === "number") next.set(row.sequence, row);
  }
  return next;
}

// Before the runtime attaches to a running turn, its persisted rows are
// already the tail's; cutting them here keeps them from flashing as history.
function prospectiveCut(runtime: TurnRuntime | null, view: SessionView | null) {
  const active = view?.active_stream;
  if (!runtime || !view || !active || !runtime.wouldAttach(view)) return null;
  if (active.checkpoint) return active.checkpoint.sequence;
  const sequences = (view.messages ?? [])
    .map((row) => (row as PersistedRow).sequence)
    .filter((s): s is number => typeof s === "number");
  return sequences.length ? Math.max(...sequences) + 1 : 0;
}

function withLatestUser(messages: UIMessage[], merged: TurnStatsMap) {
  const stats: TurnStatsMap = new Map(merged);
  const latestUser = messages.findLast((m) => m.role === "user");
  stats.forEach((value, key) => {
    if (value.isLatestUserMessage && key !== latestUser?.id) {
      stats.set(key, { ...value, isLatestUserMessage: false });
    }
  });
  if (latestUser) {
    stats.set(latestUser.id, {
      ...stats.get(latestUser.id),
      isLatestUserMessage: true,
    });
  }
  return stats;
}

function chatStatus(phase: RuntimePhase) {
  switch (phase) {
    case "connecting":
      return "submitted" as const;
    case "live":
    case "resuming":
      return "streaming" as const;
    case "failed":
      return "error" as const;
    default:
      return "ready" as const;
  }
}

function drainedRowCount(snapshot: RuntimeSnapshot) {
  let count = 0;
  for (const seg of snapshot.segments) {
    if (seg.kind !== "turn") continue;
    count += seg.log.rows.filter((row) => row.role === "user").length;
  }
  return count;
}

function viewOf(data: unknown): SessionView | null {
  const response = data as { status?: number; data?: SessionView } | undefined;
  return response?.status === 200 && response.data ? response.data : null;
}

function textOf(input: { parts: UIMessage["parts"] }) {
  return input.parts.map((p) => (p.type === "text" ? p.text : "")).join("");
}

function isComposerEmpty() {
  const composer = document.getElementById(
    "chat-input",
  ) as HTMLTextAreaElement | null;
  return !composer || composer.value.length === 0;
}

function subscribeNothing() {
  return () => {};
}

function emptySnapshot() {
  return EMPTY_SNAPSHOT;
}
