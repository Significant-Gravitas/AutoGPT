import { getV2GetSession } from "@/app/api/__generated__/endpoints/chat/chat";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { AuthTokenUnavailableError } from "@/lib/autogpt-server-api/helpers";
import { ImpersonationState } from "@/lib/impersonation";
import { environment } from "@/services/environment";
import {
  organizationRefusalMessage,
  withRefusedScopeHandling,
} from "@/services/org-team/lost-organization";
import * as Sentry from "@sentry/nextjs";
import type { FileUIPart, UIMessage } from "ai";
import { v4 as uuidv4 } from "uuid";

import { holdBehindStops } from "../chatRequestOrder";
import { streamRequestBody } from "../copilotStreamTransport";
import {
  CopilotAuthError,
  getCopilotAuthHeaders,
  isEngineSwitchPart,
} from "../helpers";
import type { CopilotLlmModel } from "../store";
import { isTokenDevtoolEnabled } from "../tokenDevtool/gate";
import { createUsageCapturingFetch } from "../tokenDevtool/usageTap";
import { fetchSse, type SseFrame } from "./sseClient";
import { TextReveal } from "./textReveal";
import { applyEntry, type StreamEntry, type WireChunk } from "./turnConverter";
import { appendErrorMarker, seedTurnLog, type PersistedRow } from "./turnLog";
import { diffRows, formatDiffs, sha256Hex } from "./turnShadow";
import {
  checkpointOf,
  chipKey,
  closeBlocks,
  FROZEN_NOTE,
  gapBeforePrompt,
  gapBeforeTurn,
  gapSegment,
  hasOpenParts,
  INTERRUPTED_MARKER,
  keepIdentity,
  lastCheckpoint,
  locatePrompt,
  mergeRows,
  newTurnSegment,
  persistedPromptId,
  persistedRows,
  promptFloor,
  lastReplySequence,
  reconcileTurn,
  tailEndSequence,
  turnRows,
  userSegment,
  withMarker,
  withPromptRow,
  withStopMarker,
  type Segment,
  type TurnCheckpoint,
  type TurnSegment,
  type UserSegment,
} from "./turnTail";

/** No byte for this long means the connection is dead: the route and the
 *  listener heartbeat every 10 s and the SDK engine every 10 s of silence. */
export const LIVENESS_MS = 30_000;
/** The load balancer cuts an SSE at 30 minutes; rotate before it does. */
export const ROTATE_AFTER_MS = 25 * 60_000;
const BACKOFF_MS = [1_000, 2_000, 4_000, 8_000, 16_000];
const TOKEN_RETRY_MS = 1_000;
const ANOMALY_RETRY_MS = 30_000;
const INDICATOR_AFTER_FAILURES = 2;
const CATCHING_UP_AFTER_MS = 2_000;
const TICK_MS = 5_000;
const EMIT_THROTTLE_MS = 30;
const FROZEN_POLL_MS = 10_000;
const QUEUED_POLL_MS = 10_000;
// A tab away this long re-reads an idle chat on return, as the flag-off chat does.
const WAKE_REREAD_MS = 30_000;
// A phone often wakes before its network does.
const REREAD_RETRY_MS = [2_000, 4_000, 8_000];
// How long a stopped turn waits for its last rows once a read finds them
// unsaved; the engine saves them a couple of seconds after the turn's end.
const STOPPED_ROWS_WAIT_MS = 10_000;
// The backend marks a queued turn running a moment before its stream exists;
// past this, the stream is not coming.
const QUEUE_START_GRACE_MS = 2 * 60_000;
const FINISH_PROBE_MS = 500;
// A server-started continuation (engine switch, approval wake) is dispatched
// after the turn ends; its meta can lag the finish by a few seconds.
export const CONTINUATION_PROBES = 8;
const SETTLE_PROBES = 3;
const MAX_RESYNCS_PER_TURN = 1;
// Resyncing on an orphan tool output, which the backend does persist, would
// loop; only a fold that lost track of a block or a call is rebuilt.
const RESYNC_REASONS = new Set([
  "unknown block",
  "closed block",
  "input changed",
]);

export const ANOMALY_TOAST = {
  title: "Connection lost",
  description: "We keep trying; your expert may still be working.",
};

export type RuntimePhase =
  | "idle"
  | "connecting"
  | "live"
  | "resuming"
  | "finished"
  | "failed";

/** A passive, inline state; never a toast. */
export type RuntimeNotice = "catching-up" | "reconnecting" | "offline" | null;

export interface RuntimeSnapshot {
  /** The tail this runtime owns, in order; history before it is the DB view's. */
  segments: readonly Segment[];
  /** First DB sequence the tail owns; null while it owns nothing. */
  ownedFrom: number | null;
  phase: RuntimePhase;
  notice: RuntimeNotice;
  error: Error | null;
  stopped: boolean;
  /** Checking for the end-of-turn reconcile or a continuation after it. */
  probing: boolean;
}

export interface SessionView {
  user_id?: string | null;
  is_multiplayer?: boolean;
  messages?: readonly unknown[] | null;
  has_more_messages?: boolean;
  chat_status?: string | null;
  active_stream?: {
    turn_id: string;
    checkpoint?: TurnCheckpoint | null;
  } | null;
}

export interface RuntimeDeps {
  baseUrl: () => string;
  headers: () => Promise<Record<string, string>>;
  fetch: typeof fetch;
  fetchSession: () => Promise<SessionView | null>;
  /** Who the requests are made as, or null while that isn't known. */
  viewerId: () => string | null;
  toast: (options: { title: string; description: string }) => void;
  report: (kind: string, extra: Record<string, unknown>) => void;
}

export interface RuntimeHandlers {
  /** A turn's error entry or a refused send, with the provider failure sent before it. */
  onError?: (error: Error, providerFailure: unknown) => void;
  /** `expired`: the stream went away before the turn's finish or error, so
   *  the stored view stood in for it. */
  onTurnEnd?: (turn: { expired: boolean }) => void;
  /** With tasks on, a turn's checkpoint gives the rows before it back to history. */
  tasksOn?: boolean;
}

export type SendInput =
  | { text: string; files?: FileUIPart[]; metadata?: unknown }
  | { parts: UIMessage["parts"]; metadata?: unknown };

interface Connection {
  kind: "post" | "resume";
  controller: AbortController;
  openedAt: number;
  lastFrameAt: number;
  frames: number;
  entries: number;
  turnId: string | null;
  closedByClient: boolean;
  syntheticError: string | null;
  /** A send's own prompt segment, by key. */
  prompt: string | null;
  /** The backend queued this send behind the session's running turn. */
  followUp: boolean;
}

/** What the classification needs to know about a connection that is gone. */
type Lost = Pick<
  Connection,
  "turnId" | "openedAt" | "syntheticError" | "prompt"
>;

type ConnectionEnd =
  | { kind: "closed" }
  | { kind: "refused"; status: number; body: unknown }
  | { kind: "failed"; error: unknown }
  | { kind: "denied"; error: CopilotAuthError };

/** A lost send's check, held until the session can show whether it arrived. */
interface PendingCheck {
  lost: Lost;
  end: ConnectionEnd;
}

interface QueueWatch {
  timer: ReturnType<typeof setTimeout> | null;
  claimedAt: number | null;
}

interface TurnBookkeeping {
  verified: number;
  reportedErrors: number;
  resyncs: number;
  sawModeChange: boolean;
  /** When a read first found a stopped turn's last rows unsaved. */
  awaitingRowsSince: number | null;
}

/**
 * The chat's connection to a session's running turn: one connection slot,
 * one cursor per turn, and a tail of segments rendered from the rows the
 * backend persists. Survives unmounts in a module-level map, as the chat
 * runtime it replaces did, so switching sessions does not drop a stream.
 */
export class TurnRuntime {
  private segments: Segment[] = [];
  private ownedFrom: number | null = null;
  private slot: Connection | null = null;
  private rotating: Connection | null = null;
  private failures = 0;
  // 401/403s since the last frame; the first gets a fresh token, the second ends the turn.
  private denials = 0;
  private anomalyShown = false;
  private notice: RuntimeNotice = null;
  private error: Error | null = null;
  private stopped = false;
  // A stopped turn keeps running on the server for a moment; never re-attach to it.
  private suppressAttach = false;
  private followPending = false;
  // A resync or an expiry is rebuilding the turn; it reconnects when done.
  private recovering = false;
  // A send whose stream ended before naming its turn, while hidden or offline.
  private unresolvedPost: PendingCheck | null = null;
  // Lost sends, with no row yet, that the next view showing nothing running
  // decides: a turn ran when their check came due (another's may hold them
  // queued), or their check's retry gave way to another retry.
  private sendsBehindTurn: PendingCheck[] = [];
  // The lost send whose check waits on `retryTimer`, if a check set it.
  private retryingSend: PendingCheck | null = null;
  // Lost sends whose check no verdict, stop or give-up has ended, and those
  // of them reading the session now (`droppedChecks`).
  private checks = new Set<Lost>();
  private checking = new Set<Lost>();
  // Counts stops: one ends every lost-send recovery begun before it.
  private stops = 0;
  private providerFailure: unknown = null;
  private lastViewMaxSequence: number | null = null;
  // Whose sends these are, as the backend names their rows.
  private userId: string | null = null;
  private turns = new Map<string, TurnBookkeeping>();
  private retryTimer: ReturnType<typeof setTimeout> | null = null;
  private tickTimer: ReturnType<typeof setInterval> | null = null;
  private frozenTimer: ReturnType<typeof setInterval> | null = null;
  private queueWatch: QueueWatch | null = null;
  // Stopped while queued: its turn is not followed until the queue lets go.
  private queueDeclined = false;
  private emitTimer: ReturnType<typeof setTimeout> | null = null;
  private reveal = new TextReveal(
    () => this.segments,
    () => this.emitNow(),
  );
  private listeners = new Set<() => void>();
  private snapshot: RuntimeSnapshot;
  private handlers: RuntimeHandlers = {};
  private boundFetchSession: (() => Promise<SessionView | null>) | null = null;
  private disposed = false;
  private probes = 0;
  // The server's word that a turn ended can come while a read is out that
  // was taken before that end; one more read is owed once it settles.
  // Every path that ends a probe, a rebuild, an expiry, an ended turn's
  // connection or a re-read with a view calls settleOwedReread(). A re-read
  // whose tries all fail leaves a word said before its last try owed until
  // the next of those settles; one said during it gets tries of its own.
  private readClock = 0;
  // The latest start of a read that came back with a view.
  private readCoveredAt = 0;
  private rereadOwedAt = 0;
  private rereading = false;
  private hiddenAt: number | null = null;
  private rereadTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    readonly sessionId: string,
    private readonly deps: RuntimeDeps,
  ) {
    this.snapshot = this.buildSnapshot();
    if (typeof window !== "undefined") {
      document.addEventListener("visibilitychange", this.onVisible);
      window.addEventListener("pageshow", this.onVisible);
      document.addEventListener("resume", this.onVisible);
      window.addEventListener("online", this.onOnline);
      window.addEventListener("offline", this.onOffline);
    }
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getSnapshot = () => this.snapshot;

  /** The mounted chat's callbacks and session fetch; an unmounted runtime falls back. */
  bind(
    handlers: RuntimeHandlers,
    fetchSession: (() => Promise<SessionView | null>) | null,
  ) {
    this.handlers = handlers;
    this.boundFetchSession = fetchSession;
    return () => {
      if (this.handlers === handlers) this.handlers = {};
      if (this.boundFetchSession === fetchSession)
        this.boundFetchSession = null;
    };
  }

  /** Whether `observe(view)` would attach to the view's running turn. */
  wouldAttach(view: SessionView) {
    const active = view.active_stream;
    return (
      !!active &&
      !this.turnFor(active.turn_id) &&
      !this.suppressAttach &&
      !this.isPostPending() &&
      !this.runningTurn()
    );
  }

  // ── The five named operations ─────────────────────────────────────────

  /** POST a new turn: the prompt shows at once, and the turn follows it. */
  async send(input: SendInput, model: CopilotLlmModel | undefined) {
    const message = userMessage(`local:${uuidv4({})}`, input);
    await this.postPrompt(message, model, null);
  }

  /**
   * Send again the message no check could confirm, under the `message_id` its
   * first request named, so the server keeps one copy if it got both. Returns
   * that message, or null when there is none to send now.
   */
  resendUnconfirmed(model: CopilotLlmModel | undefined) {
    const error = this.error;
    if (!(error instanceof UnconfirmedSendError)) return null;
    // A later send still waiting on its answer goes first.
    if (this.isPostPending()) return null;
    const prompt = this.resendablePrompt(error.prompt);
    if (!prompt) return null;
    this.segments.splice(this.segments.indexOf(prompt), 1);
    // With the model chosen now, as any send is, not the first request's.
    // The send's end reaches the chat through onEnd; nobody awaits this.
    this.postPrompt(prompt.message, model, prompt.clientMessageId).catch(
      () => {},
    );
    return prompt.message;
  }

  private async postPrompt(
    message: UIMessage,
    model: CopilotLlmModel | undefined,
    clientMessageId: string | null,
  ) {
    // One request at a time: a send dropped here would be lost, so its
    // caller hears of it and keeps the message.
    if (this.isPostPending()) throw new SendInFlightError();
    this.stopped = false;
    this.suppressAttach = false;
    this.queueDeclined = false;
    this.error = null;
    this.providerFailure = null;
    const body = streamRequestBody(this.sessionId, message, model);
    if (clientMessageId) body.message_id = clientMessageId;
    this.claimTail(this.nextSequence());
    this.segments.push(
      userSegment(message, "sent", this.rowIdOf(body), body.message_id),
    );
    const posted = this.open("post", null, this.streamUrl(), {
      method: "POST",
      body: JSON.stringify(body),
      extraHeaders: { "Content-Type": "application/json" },
      prompt: message.id,
    });
    // Drawn with its request open, so the render that shows the prompt also
    // reads the send as in flight: the page queues a send made after it.
    this.emitNow();
    await posted;
  }

  /** Stop following the turn: abort, mark it stopped, and let the persisted marker reconcile into it. */
  stop() {
    const running = this.runningTurn();
    this.abortConnections();
    this.clearRetry({ keepCheck: false });
    this.stopped = true;
    this.suppressAttach = true;
    this.queueDeclined = true;
    // As a stop ends a lost send's recovery, it drops those waiting on a turn
    // or on the tab's return.
    this.stops += 1;
    this.sendsBehindTurn = [];
    this.unresolvedPost = null;
    this.checks.clear();
    this.endQueueWatch();
    this.notice = null;
    this.reveal.clear();
    if (running) {
      this.updateTurn(running.key, (seg) => ({
        ...seg,
        stopped: true,
        log: withStopMarker(seg.log),
      }));
    }
    this.emitNow();
    // No end-of-turn read follows a stop to cover a word owed meanwhile.
    this.settleOwedReread();
  }

  /** Promoted follow-ups; a drained row in the turn with the same text stands in for one. */
  appendLocalUserRows(
    entries: readonly { id: string; text: string; drainedBefore?: number }[],
  ) {
    if (entries.length === 0) return;
    this.claimTail(this.nextSequence());
    for (const entry of entries) {
      const key = chipKey(entry.id);
      if (this.segments.some((s) => s.key === key)) continue;
      this.segments.push({
        ...userSegment(userMessage(key, { text: entry.text }), "chip"),
        drainedBefore: entry.drainedBefore,
      });
    }
    this.emit();
  }

  /**
   * Drop the prompt drawn at send that will not be its own turn: the backend
   * refused it (a 429) or queued it behind the running turn.
   */
  dropUnsentUserRow() {
    const last = this.segments[this.segments.length - 1];
    if (last?.kind !== "user" || last.origin !== "sent") return;
    this.segments.pop();
    if (this.segments.length === 0) this.ownedFrom = null;
    this.emitNow();
  }

  /**
   * Every fresh session view: reconcile the turns it has finished, attach
   * to a turn it runs that this runtime does not follow, and fetch the rest
   * of a running turn the server no longer runs.
   */
  observe(view: SessionView) {
    // A view names the chat's owner, who is the viewer unless others share it.
    this.userId ??=
      (view.is_multiplayer ? this.deps.viewerId() : view.user_id) ?? null;
    const rows = persistedRows(view.messages);
    const last = rows[rows.length - 1]?.sequence;
    if (typeof last === "number") this.lastViewMaxSequence = last;
    const active = view.active_stream ?? null;
    if (!active) {
      this.suppressAttach = false;
      this.stopped = false;
    }
    for (const seg of this.segments) {
      if (seg.kind !== "turn" || seg.reconciled) continue;
      if (active?.turn_id === seg.log.turnId) continue;
      if (seg.ended || seg.stopped || seg.frozen) this.reconcile(seg, view);
    }
    if (active && this.wouldAttach(view)) this.attach(active, view);
    const running = this.runningTurn();
    if (running && active?.turn_id !== running.log.turnId && !running.frozen) {
      this.ensureConnected();
    }
    if (!running && !this.isPostPending() && !active) {
      this.settleTail(view, rows);
      this.decideSendsBehindTurn();
    }
    this.dropConfirmedError();
    this.followQueue(view);
    this.emitNow();
  }

  // A prompt reported as unconfirmed that the session now holds was sent.
  private dropConfirmedError() {
    const error = this.error;
    if (!(error instanceof UnconfirmedSendError)) return;
    const prompt = this.segments.find((s) => s.key === error.prompt);
    if (prompt?.kind === "user" && prompt.sequence !== null) this.error = null;
  }

  // ── Connection ─────────────────────────────────────────────────────────

  /**
   * Open a connection at the cursor unless one is open and delivered a frame
   * within the liveness window. One slot, so a second call inside the window
   * does nothing: two resumes never read one turn at once.
   */
  ensureConnected() {
    const running = this.runningTurn();
    if (!running?.log.turnId || running.frozen || this.recovering) return;
    if (this.slot && Date.now() - this.slot.lastFrameAt < LIVENESS_MS) return;
    this.clearRetry({ keepCheck: true });
    this.resume(running);
  }

  /** An answered approval starts the chat's next turn on the server; attach to it. */
  followBackendTurn() {
    // Like a send, it asks for a turn, so an earlier Stop no longer holds. A
    // stopped turn may still run; the approval's starts after it ends.
    if (this.stopped) this.followPending = true;
    this.stopped = false;
    this.suppressAttach = false;
    this.queueDeclined = false;
    if (this.runningTurn() || this.isPostPending()) {
      this.followPending = true;
      return;
    }
    const last = this.segments.findLast(
      (s): s is TurnSegment => s.kind === "turn",
    );
    void this.probe(last?.log.turnId ?? null, CONTINUATION_PROBES, true);
  }

  /**
   * The server says a turn in the chat ended, maybe another tab's or
   * device's, or the live connection is back and may have missed one: an
   * idle chat reads the session again. A turn this tab follows or just
   * finished reads it anyway.
   */
  rereadIfIdle() {
    if (this.disposed) return;
    // Busy, with a read out or a turn or send of its own: the word is owed,
    // and a read that starts after it, such as the turn's own end-of-turn
    // read, covers it.
    if (
      this.recovering ||
      this.probes > 0 ||
      this.rereading ||
      !this.isIdle()
    ) {
      this.rereadOwedAt = ++this.readClock;
      return;
    }
    void this.reread();
  }

  // A read that started after the server's word covers it; otherwise the
  // owed read happens now, if the chat is still idle.
  private settleOwedReread() {
    if (this.disposed || this.probes > 0 || this.recovering || this.rereading)
      return;
    if (!this.rereadOwedAt) return;
    const owed = this.rereadOwedAt > this.readCoveredAt;
    this.rereadOwedAt = 0;
    if (owed) this.rereadIfIdle();
  }

  dispose() {
    this.disposed = true;
    this.abortConnections();
    this.clearRetry({ keepCheck: false });
    this.checks.clear();
    this.reveal.dispose();
    this.endQueueWatch();
    for (const timer of [this.tickTimer, this.frozenTimer]) {
      if (timer) clearInterval(timer);
    }
    for (const timer of [this.emitTimer, this.rereadTimer]) {
      if (timer) clearTimeout(timer);
    }
    if (typeof window !== "undefined") {
      document.removeEventListener("visibilitychange", this.onVisible);
      window.removeEventListener("pageshow", this.onVisible);
      document.removeEventListener("resume", this.onVisible);
      window.removeEventListener("online", this.onOnline);
      window.removeEventListener("offline", this.onOffline);
    }
  }

  /**
   * The prompts of lost sends whose check no slot, list or running check holds
   * and no verdict, stop or give-up ended: none, unless a path drops one.
   */
  droppedChecks() {
    const held = [
      this.unresolvedPost,
      this.retryingSend,
      ...this.sendsBehindTurn,
    ];
    return [...this.checks]
      .filter(
        (lost) =>
          !this.checking.has(lost) && !held.some((h) => h?.lost === lost),
      )
      .map((lost) => lost.prompt);
  }

  isIdle() {
    return !this.slot && !this.runningTurn() && !this.isPostPending();
  }

  private resume(seg: TurnSegment) {
    const turnId = seg.log.turnId;
    if (!turnId) return;
    this.abortSlot();
    void this.open("resume", turnId, this.resumeUrl(turnId, seg.log.cursor));
  }

  // Rotation opens the second connection first and retires the first on the
  // second's first frame; entries both deliver are dropped by the cursor.
  private rotate() {
    const running = this.runningTurn();
    const turnId = running?.log.turnId;
    if (!running || !turnId || this.rotating) return;
    void this.open(
      "resume",
      turnId,
      this.resumeUrl(turnId, running.log.cursor),
      {},
      true,
    );
  }

  private async open(
    kind: Connection["kind"],
    turnId: string | null,
    url: string,
    init: {
      method?: string;
      body?: string;
      extraHeaders?: object;
      prompt?: string;
    } = {},
    asRotation = false,
  ) {
    const now = Date.now();
    const conn: Connection = {
      kind,
      controller: new AbortController(),
      openedAt: now,
      lastFrameAt: now,
      frames: 0,
      entries: 0,
      turnId,
      closedByClient: false,
      syntheticError: null,
      prompt: init.prompt ?? null,
      followUp: false,
    };
    if (asRotation) this.rotating = conn;
    else {
      this.abortSlot();
      this.slot = conn;
    }
    this.ensureTicking();
    this.emit();
    let end: ConnectionEnd;
    try {
      const headers = await this.authHeaders(conn);
      const result = await fetchSse(
        url,
        {
          method: init.method ?? "GET",
          body: init.body,
          headers: { ...headers, ...init.extraHeaders },
          signal: conn.controller.signal,
        },
        (frame) => this.onFrame(conn, frame),
        this.deps.fetch,
      );
      end = result.ok
        ? { kind: "closed" }
        : { kind: "refused", status: result.status, body: result.body };
    } catch (error) {
      end =
        error instanceof CopilotAuthError
          ? { kind: "denied", error }
          : { kind: "failed", error };
    }
    this.onEnd(conn, end);
  }

  // A failed session lookup reads as a sign-out and a failed mint is transient,
  // so a connection asks once more before it counts either.
  private async authHeaders(conn: Connection | null) {
    try {
      return await this.deps.headers();
    } catch (error) {
      const askAgain =
        error instanceof CopilotAuthError ||
        error instanceof AuthTokenUnavailableError;
      if (!askAgain) throw error;
      await sleep(TOKEN_RETRY_MS);
      if (conn?.controller.signal.aborted) throw error;
      return this.deps.headers();
    }
  }

  // A session read fails alike signed out and offline; only a token lookup
  // the service answered, with no session, says the user is signed out.
  private async signedOut() {
    try {
      await this.authHeaders(null);
      return false;
    } catch (error) {
      return error instanceof CopilotAuthError;
    }
  }

  private onFrame(conn: Connection, frame: SseFrame) {
    if (conn !== this.slot && conn !== this.rotating) return;
    conn.lastFrameAt = Date.now();
    conn.frames += 1;
    if (conn === this.rotating && conn.frames === 1) {
      const retired = this.slot;
      this.slot = conn;
      this.rotating = null;
      retired?.controller.abort();
      if (retired) retired.closedByClient = true;
    }
    // Every response ends with [DONE]; only an entry or a heartbeat shows the
    // route is following a running turn.
    if (frame.kind === "entry" || frame.kind === "comment")
      this.resetFailures();
    if (frame.kind === "entry") {
      conn.entries += 1;
      this.applyFrom(conn, frame.entry);
    } else if (
      frame.kind === "synthetic" &&
      frame.chunk.type === "data-turn-error"
    ) {
      this.onRecoveredError(conn, frame.chunk.data);
    } else if (frame.kind === "synthetic" && frame.chunk.type === "error") {
      conn.syntheticError = str(frame.chunk.errorText);
    } else if (
      frame.kind === "synthetic" &&
      frame.chunk.type === "data-follow-up-queued"
    ) {
      conn.followUp = true;
    }
    this.emit();
  }

  private onRecoveredError(conn: Connection, data: unknown) {
    if (
      !data ||
      typeof data !== "object" ||
      !("turnId" in data) ||
      !("errorText" in data) ||
      typeof data.turnId !== "string" ||
      !data.turnId ||
      typeof data.errorText !== "string" ||
      (conn.turnId !== null && conn.turnId !== data.turnId)
    )
      return;
    let seg = this.turnFor(data.turnId);
    if (!seg) {
      if (conn.kind !== "post" || conn.turnId !== null) return;
      seg = newTurnSegment(
        data.turnId,
        seedTurnLog({ turnId: data.turnId, rows: [], checkpoint: null }),
      );
      this.segments.push(seg);
    }
    conn.turnId = data.turnId;
    if (seg.ended || seg.stopped || seg.frozen) return;
    const { errorText, turnId } = data;
    this.reveal.clear();
    this.updateTurn(seg.key, (s) => {
      const log = appendErrorMarker(s.log, `terminal:${turnId}`, errorText);
      const marker = log.rows.at(-1);
      return {
        ...s,
        log,
        recoveredError:
          marker?.key === `error:terminal:${turnId}` ? marker : null,
      };
    });
    this.onChunk(seg.key, { type: "error", errorText });
    this.endTurn(seg.key);
  }

  private applyFrom(conn: Connection, entry: StreamEntry) {
    let seg = this.turnFor(entry.turn);
    if (!seg) {
      if (conn.kind !== "post" || conn.turnId !== null) return;
      seg = newTurnSegment(
        entry.turn,
        seedTurnLog({ turnId: entry.turn, rows: [], checkpoint: null }),
      );
      this.segments.push(seg);
    }
    conn.turnId = entry.turn;
    if (seg.ended || seg.stopped || seg.frozen) return;
    const next = applyEntry(seg.log, entry);
    if (next === seg.log) return;
    if (conn.kind === "post") this.reveal.track(seg.log, next);
    else this.reveal.clear();
    const key = seg.key;
    this.updateTurn(key, (s) => ({ ...s, log: next }));
    this.fitTailToTurnStart(key, next.checkpoints[0]?.sequence);
    this.onChunk(key, entry.chunk);
    this.checkProtocol(key);
    void this.verifyCheckpoints(key);
    // The turn is over at an id-bearing finish, and failed at an id-bearing error.
    if (entry.chunk.type === "finish" || entry.chunk.type === "error") {
      this.endTurn(key);
    }
  }

  private onChunk(key: string, chunk: WireChunk) {
    if (chunk.type === "data-provider-failure")
      this.providerFailure = chunk.data;
    if (isEngineSwitchPart(chunk)) this.bookkeeping(key).sawModeChange = true;
    if (chunk.type === "error") {
      const failure = this.providerFailure;
      this.providerFailure = null;
      this.handlers.onError?.(new Error(str(chunk.errorText)), failure);
    }
  }

  private onEnd(conn: Connection, end: ConnectionEnd) {
    if (conn === this.rotating) {
      this.rotating = null;
      return;
    }
    if (conn !== this.slot || this.disposed) return;
    this.slot = null;
    this.emit();
    if (conn.closedByClient) return;
    const seg = conn.turnId ? this.turnFor(conn.turnId) : null;
    if (seg && (seg.ended || seg.stopped || seg.frozen)) {
      // The turn's end-of-turn read can land while its response is still
      // open, which keeps a word owed then waiting for this close.
      this.settleOwedReread();
      return;
    }
    if (end.kind === "denied") {
      this.giveUp(end.error);
      return;
    }
    if (end.kind === "refused" && conn.kind === "post") {
      this.refusedSend(end);
      return;
    }
    // No token could be minted, so the send never left: nothing to look for.
    if (
      conn.kind === "post" &&
      end.kind === "failed" &&
      end.error instanceof AuthTokenUnavailableError
    ) {
      this.error = end.error;
      this.emitNow();
      this.handlers.onError?.(end.error, null);
      return;
    }
    if (!seg) {
      // The page shows a queued follow-up as a chip; the prompt drawn at
      // send would sit above the running turn and take that turn's prompt row.
      if (conn.followUp) this.dropUnsentUserRow();
      this.findLostTurn(conn, end);
      return;
    }
    if (end.kind === "refused") {
      if (end.status === 409) void this.resync(seg.key, checkpointOf(end.body));
      else if (end.status === 410 || end.status === 204)
        void this.expire(seg.key);
      else if (end.status === 401 || end.status === 403) this.denied(seg, end);
      else if (end.status === 404) this.giveUp(new ChatUnavailableError());
      else this.retry(conn);
      return;
    }
    // A clean close after entries but without the turn's finish is an expected
    // cut (a proxy restart, the route's own error frame): resume at once.
    if (end.kind === "closed" && conn.entries > 0) this.resume(seg);
    else if (end.kind === "closed") void this.closedEmpty(seg.key, conn);
    else this.retry(conn);
  }

  // A read that yields no entry may be of a turn the server stopped running
  // without storing its finish; resuming it again would loop.
  private async closedEmpty(key: string, lost: Lost) {
    const view = await this.recover(() => this.fetchView());
    const seg = this.segmentByKey(key);
    if (seg?.kind !== "turn" || seg.ended || seg.stopped || seg.frozen) return;
    if (view && view.active_stream?.turn_id !== seg.log.turnId)
      void this.expire(key, view);
    else this.retry(lost);
  }

  /**
   * The disconnect classification (design §1.7). Hidden, offline and
   * rotation-age cuts resume silently; only a run of failures while the tab
   * is visible and online reaches the one alarming toast.
   */
  private retry(lost: Lost, end: ConnectionEnd = { kind: "closed" }) {
    const running = this.runningTurn();
    if (!running && lost.turnId !== null) return;
    const offline =
      typeof navigator !== "undefined" && navigator.onLine === false;
    if (
      lost.turnId === null &&
      (offline || document.visibilityState === "hidden")
    )
      this.holdUntilBack(lost, end);
    if (document.visibilityState === "hidden") return;
    if (offline) {
      this.notice = "offline";
      this.emitNow();
      return;
    }
    const check = lost.turnId === null ? { lost, end } : null;
    if (Date.now() - lost.openedAt >= ROTATE_AFTER_MS && running) {
      // The check waits for the turn instead.
      if (check) this.sendsBehindTurn.push(check);
      this.resume(running);
      return;
    }
    this.failures += 1;
    if (this.failures >= INDICATOR_AFTER_FAILURES) this.notice = "reconnecting";
    if (this.failures >= BACKOFF_MS.length && !this.anomalyShown) {
      this.anomalyShown = true;
      this.deps.toast(ANOMALY_TOAST);
    }
    const delay = BACKOFF_MS[this.failures - 1] ?? ANOMALY_RETRY_MS;
    this.clearRetry({ keepCheck: true });
    this.retryingSend = check;
    this.retryTimer = setTimeout(() => {
      this.retryTimer = null;
      this.retryingSend = null;
      if (!this.runningTurn()) void this.recoverUnknownTurn(lost, end);
      else {
        // A turn started meanwhile, maybe a later send's: the check waits.
        if (check) this.sendsBehindTurn.push(check);
        this.ensureConnected();
      }
    }, delay);
    this.emitNow();
  }

  private refusedSend(end: Extract<ConnectionEnd, { kind: "refused" }>) {
    if (isMessageTooLong(end.body)) {
      this.error = new MessageTooLongError(refusalText(end), end.status);
    } else {
      this.reportIfUnexpected(end);
      this.error = new SendRefusedError(refusalText(end), end.status);
    }
    this.emitNow();
    this.handlers.onError?.(this.error, null);
    // No turn ran, so no end-of-turn read will cover a word owed meanwhile.
    this.settleOwedReread();
  }

  // The first refusal may be a token that expired in flight; refused again,
  // a 401 means signed out and a 403 means no access.
  private denied(
    seg: TurnSegment,
    end: Extract<ConnectionEnd, { kind: "refused" }>,
  ) {
    this.denials += 1;
    if (this.denials === 1) this.resume(seg);
    else if (end.status === 401) this.giveUp(new CopilotAuthError());
    else {
      this.reportIfUnexpected(end);
      this.giveUp(new SendRefusedError(refusalText(end), end.status));
    }
  }

  // The banner tells the user we were notified of these. A refusal of work in
  // the organization, lost or archived, is the backend's to give, not a bug.
  private reportIfUnexpected(end: Extract<ConnectionEnd, { kind: "refused" }>) {
    if (!isUnexpectedRefusal(end.status)) return;
    if (organizationRefusalMessage(end.status, end.body)) return;
    this.deps.report("refused", {
      status: end.status,
      body: reportableBody(end.body),
    });
  }

  /** A refusal no retry can change: end the turn where it stands and say why. */
  private giveUp(error: Error) {
    const running = this.runningTurn();
    this.abortConnections();
    this.clearRetry({ keepCheck: false });
    this.unresolvedPost = null;
    this.sendsBehindTurn = [];
    this.checks.clear();
    if (running) {
      this.updateTurn(running.key, (seg) => ({
        ...seg,
        ended: true,
        log: closeBlocks(seg.log),
      }));
    }
    this.resetFailures();
    this.error = error;
    this.emitNow();
    this.handlers.onError?.(error, null);
  }

  // A send whose stream ended before naming its turn: the session view says
  // whether the turn runs, once the tab can ask.
  private findLostTurn(lost: Lost, end: ConnectionEnd) {
    this.checks.add(lost);
    const offline =
      typeof navigator !== "undefined" && navigator.onLine === false;
    if (offline) {
      this.notice = "offline";
      this.emitNow();
    }
    if (document.visibilityState === "hidden" || offline)
      this.holdUntilBack(lost, end);
    else void this.recoverUnknownTurn(lost, end);
  }

  // One send waits for the tab to come back; one it would replace waits on
  // `sendsBehindTurn` instead.
  private holdUntilBack(lost: Lost, end: ConnectionEnd) {
    const held = this.unresolvedPost;
    if (held && held.lost !== lost) this.sendsBehindTurn.push(held);
    this.unresolvedPost = { lost, end };
  }

  private async recoverUnknownTurn(lost: Lost, end: ConnectionEnd) {
    this.checking.add(lost);
    try {
      await this.checkLostSend(lost, end);
    } finally {
      this.checking.delete(lost);
    }
  }

  // The turn registers a beat after the POST answers, so the view is asked a
  // few times before the send is reported as failed.
  private async checkLostSend(lost: Lost, end: ConnectionEnd) {
    // Not `stopped`: any idle view clears it, a moment after a stop.
    const stops = this.stops;
    const ended = () => this.disposed || this.stops !== stops;
    for (let i = 0; i < CONTINUATION_PROBES; i++) {
      const view = await this.fetchView();
      if (ended()) return;
      if (!view) {
        const signedOut = await this.signedOut();
        if (ended()) return;
        if (signedOut) this.giveUp(new CopilotAuthError());
        else this.retry(lost, end);
        return;
      }
      const attaching = this.wouldAttach(view);
      this.observe(view);
      // Another's running turn may hold the send queued until it ends.
      const behind = !!this.runningTurn() && this.sendInDoubt(lost, end);
      if (behind) this.sendsBehindTurn.push({ lost, end });
      if (attaching || behind) {
        if (!behind) this.checks.delete(lost);
        this.resetFailures();
        return;
      }
      // The session reads "running" from before the prompt row is written
      // until the turn is released, so a landed prompt outside it is final.
      if (
        this.lostSendLanded(lost.prompt) &&
        (this.runningTurn() || view.chat_status !== "running")
      )
        break;
      await sleep(FINISH_PROBE_MS);
    }
    if (ended()) return;
    this.checks.delete(lost);
    this.resetFailures();
    if (this.sendInDoubt(lost, end))
      this.error = lostSendError(lost, end, this.resendablePrompt(lost.prompt));
    this.emitNow();
  }

  // Its stream failed or said so, and nothing shows it arrived.
  private sendInDoubt(lost: Lost, end: ConnectionEnd) {
    return (
      (end.kind === "failed" || !!lost.syntheticError) &&
      !this.lostSendLanded(lost.prompt)
    );
  }

  // The send arrived: its prompt took its row, or the turn after it is
  // followed. A prompt the session has no row for stays above a turn this
  // tab attached to only when the view lacked the message the turn answers.
  private lostSendLanded(promptKey: string | null) {
    const index = this.segments.findIndex((s) => s.key === promptKey);
    const prompt = this.segments[index];
    if (prompt?.kind !== "user") return false;
    return (
      prompt.sequence !== null || this.segments[index + 1]?.kind === "turn"
    );
  }

  // The prompt Send again would post: still without its row, and with the
  // `message_id` its first request named. A fresh id would let the server
  // keep a second copy if it took the first.
  private resendablePrompt(key: string | null) {
    const prompt = this.segments.find((s) => s.key === key);
    if (prompt?.kind !== "user" || prompt.sequence !== null) return null;
    return prompt.clientMessageId === null ? null : prompt;
  }

  // With nothing running, the session shows whether each send that
  // another's turn may have held queued arrived.
  private decideSendsBehindTurn() {
    if (this.disposed) return;
    for (const behind of this.sendsBehindTurn.splice(0))
      void this.recoverUnknownTurn(behind.lost, behind.end);
  }

  // ── The turn's lifecycle ───────────────────────────────────────────────

  private attach(
    active: NonNullable<SessionView["active_stream"]>,
    view: SessionView,
  ) {
    const rows = persistedRows(view.messages);
    const checkpoint = active.checkpoint ?? null;
    const start = checkpoint
      ? checkpoint.sequence
      : (this.lastViewMaxSequence ?? -1) + 1;
    // A prompt the session has no row for is not this turn's once the view
    // shows the message the turn answers: a read can list the messages from
    // before the turn's own prompt was written.
    const answered = rows.find((r) => r.sequence === start - 1);
    const unwritten =
      answered?.role === "user" ? this.takeUnwrittenPrompts(view, rows) : [];
    // If a sent prompt at the tail already has its own saved row (different
    // from the row this turn answers), pair it with its own row first so it
    // never sits immediately before another tab's turn.
    const tailPrompt = this.segments[this.segments.length - 1];
    if (
      answered?.role === "user" &&
      tailPrompt?.kind === "user" &&
      tailPrompt.sequence === null &&
      tailPrompt.persistedId &&
      answered.id !== tailPrompt.persistedId
    ) {
      const ownRow = locatePrompt(
        tailPrompt,
        rows,
        promptFloor(this.segments, this.segments.length - 1, this.ownedFrom),
      );
      if (
        ownRow &&
        typeof ownRow.sequence === "number" &&
        ownRow.sequence < start
      ) {
        this.segments[this.segments.length - 1] = withPromptRow(
          tailPrompt,
          ownRow,
        );
        this.placeGapBefore(this.segments.length - 1, view, rows);
      }
    }
    // Rows another tab (or the server) persisted between the tail and this turn.
    const gap =
      this.ownedFrom === null
        ? null
        : gapBeforeTurn(this.segments, start, rows, windowStart(view, rows));
    if (gap) this.segments.push(gap);
    this.claimTail(start);
    const seg = newTurnSegment(
      active.turn_id,
      seedTurnLog({ turnId: active.turn_id, rows, checkpoint }),
      start,
    );
    this.segments.push(seg);
    this.putBack(unwritten);
    this.error = null;
    this.resume(seg);
  }

  private endTurn(key: string) {
    this.updateTurn(key, (seg) => ({ ...seg, ended: true }));
    this.resetFailures();
    this.emitNow();
    this.handlers.onTurnEnd?.({ expired: false });
    const seg = this.segmentByKey(key);
    if (seg?.kind !== "turn") return;
    const continuation =
      this.bookkeeping(key).sawModeChange || this.followPending;
    this.followPending = false;
    void this.probe(
      seg.log.turnId,
      continuation ? CONTINUATION_PROBES : SETTLE_PROBES,
      continuation,
    );
  }

  /**
   * Fetch the session view until it no longer runs `turnId`: the end-of-turn
   * reconcile, and the attach to a continuation it starts.
   */
  private async probe(
    turnId: string | null,
    attempts: number,
    awaitContinuation: boolean,
  ) {
    this.probes += 1;
    this.emitNow();
    let read = false;
    try {
      for (let i = 0; i < attempts; i++) {
        await sleep(FINISH_PROBE_MS);
        if (this.disposed || this.stopped) return;
        const view = await this.fetchView();
        if (!view) continue;
        read = true;
        this.observe(view);
        const active = view.active_stream?.turn_id ?? null;
        if (active && active !== turnId) return;
        if (!active && !awaitContinuation) return;
      }
    } finally {
      this.probes -= 1;
      if (!this.disposed) this.emitNow();
      // No view came to decide the sends waiting on the turn; their own
      // checks read again, and retry while reads fail.
      if (!read && !this.runningTurn() && !this.isPostPending())
        this.decideSendsBehindTurn();
      this.settleOwedReread();
    }
  }

  // A turn queued behind the user's running cap starts when another of their
  // turns ends, which nothing tells this tab; watch the view until it runs.
  private followQueue(view: SessionView) {
    const status = view.chat_status;
    if (status !== "queued" && status !== "running") this.queueDeclined = false;
    const queued = status === "queued" && !view.active_stream;
    const claimed =
      status === "running" && !view.active_stream && !!this.queueWatch;
    if (this.queueDeclined || (!queued && !claimed)) {
      this.endQueueWatch();
      return;
    }
    const watch = this.queueWatch ?? this.startQueueWatch();
    if (!claimed) {
      watch.claimedAt = null;
      return;
    }
    watch.claimedAt ??= Date.now();
    const waited = Date.now() - watch.claimedAt;
    if (waited < QUEUE_START_GRACE_MS) return;
    this.deps.report("queue_start_stalled", { waitedMs: waited });
    this.endQueueWatch();
  }

  private startQueueWatch() {
    const watch: QueueWatch = { timer: null, claimedAt: null };
    this.queueWatch = watch;
    this.pollQueue(watch);
    return watch;
  }

  // Scheduled after each read settles, so a slow read never overlaps the next.
  private pollQueue(watch: QueueWatch) {
    watch.timer = setTimeout(async () => {
      watch.timer = null;
      const view = await this.fetchView();
      if (this.queueWatch !== watch || this.disposed) return;
      if (view) this.observe(view);
      if (this.queueWatch === watch) this.pollQueue(watch);
    }, QUEUED_POLL_MS);
  }

  private endQueueWatch() {
    if (this.queueWatch?.timer) clearTimeout(this.queueWatch.timer);
    this.queueWatch = null;
  }

  /**
   * Rebuild the turn from the DB rows at a checkpoint and tail the stream
   * from there: a trimmed stream, a protocol error, a digest mismatch. A
   * second one on the same turn freezes it instead, so a real bug cannot
   * become a reconnect storm.
   */
  private async resync(key: string, checkpoint: TurnCheckpoint | null) {
    const book = this.bookkeeping(key);
    if (book.resyncs >= MAX_RESYNCS_PER_TURN) {
      void this.freeze(key);
      return;
    }
    book.resyncs += 1;
    this.abortSlot();
    const view = await this.recover(() => this.fetchView());
    const seg = this.segmentByKey(key);
    if (seg?.kind !== "turn" || !seg.log.turnId) return;
    if (!view) {
      book.resyncs -= 1;
      this.retry({
        turnId: seg.log.turnId,
        openedAt: Date.now(),
        syntheticError: null,
        prompt: null,
      });
      return;
    }
    const active = view.active_stream;
    const at =
      checkpoint ??
      (active?.turn_id === seg.log.turnId ? active.checkpoint : null) ??
      lastCheckpoint(seg.log);
    const seeded = seedTurnLog({
      turnId: seg.log.turnId,
      rows: persistedRows(view.messages),
      checkpoint: at,
    });
    book.verified = 0;
    book.reportedErrors = 0;
    this.updateTurn(key, (s) => ({
      ...s,
      log: { ...seeded, rows: keepIdentity(s.log.rows, seeded.rows) },
    }));
    this.fitTailToTurnStart(key, at?.sequence);
    const next = this.segmentByKey(key);
    if (next?.kind === "turn") this.resume(next);
  }

  // The stream is gone: the DB view is the whole truth, and a turn that
  // stopped mid-part renders as interrupted.
  private async expire(key: string, known: SessionView | null = null) {
    const view = known ?? (await this.recover(() => this.fetchView()));
    const seg = this.segmentByKey(key);
    if (seg?.kind !== "turn") return;
    if (!view) {
      this.retry({
        turnId: seg.log.turnId,
        openedAt: Date.now(),
        syntheticError: null,
        prompt: null,
      });
      return;
    }
    const persisted = turnRows(
      this.segments,
      this.ownedFrom,
      seg,
      persistedRows(view.messages),
    );
    const interrupted = hasOpenParts(seg.log);
    this.updateTurn(key, (s) => {
      const rows = persisted
        ? mergeRows(s.log.rows, persisted.rows)
        : s.log.rows;
      return {
        ...s,
        ended: true,
        reconciled: persisted !== null,
        log: {
          ...closeBlocks(s.log),
          status: "finished",
          rows: interrupted
            ? withMarker(
                rows,
                `interrupted:${s.log.turnId}`,
                INTERRUPTED_MARKER,
              )
            : rows,
        },
      };
    });
    this.resetFailures();
    this.emitNow();
    this.handlers.onTurnEnd?.({ expired: true });
    this.observe(view);
    // The rebuild's read settled while this turn still ran here, so a word
    // said during that read is still owed.
    this.settleOwedReread();
  }

  // Show the persisted rows with a note, and poll until the turn is over.
  private async freeze(key: string) {
    this.abortSlot();
    this.clearRetry({ keepCheck: true });
    const view = await this.fetchView();
    this.updateTurn(key, (seg) => {
      const persisted = view
        ? turnRows(
            this.segments,
            this.ownedFrom,
            seg,
            persistedRows(view.messages),
          )
        : null;
      return {
        ...seg,
        frozen: true,
        log: {
          ...closeBlocks(seg.log),
          rows: withMarker(
            persisted?.rows ?? seg.log.rows,
            `frozen:${seg.log.turnId}`,
            FROZEN_NOTE,
          ),
        },
      };
    });
    this.deps.report("frozen", { turnId: key });
    this.notice = null;
    this.emitNow();
    if (this.frozenTimer) clearInterval(this.frozenTimer);
    this.frozenTimer = setInterval(async () => {
      const next = await this.fetchView();
      if (next) this.observe(next);
      const seg = this.segmentByKey(key);
      if (seg?.kind === "turn" && seg.reconciled && this.frozenTimer) {
        clearInterval(this.frozenTimer);
        this.frozenTimer = null;
      }
    }, FROZEN_POLL_MS);
  }

  private reconcile(seg: TurnSegment, view: SessionView) {
    const rows = persistedRows(view.messages);
    const persisted = turnRows(this.segments, this.ownedFrom, seg, rows);
    if (!persisted) return;
    // The session GET returns a window; a turn starting before it waits.
    const firstRowSequence = rows[0]?.sequence ?? Infinity;
    if (
      view.has_more_messages !== false &&
      firstRowSequence > persisted.start
    ) {
      const ownUserTexts = new Set(
        seg.log.rows.filter((r) => r.role === "user").map((r) => r.content),
      );
      const sequence = lastReplySequence(persisted.raw, ownUserTexts);
      // A turn whose rows left the window keeps the id it already learned.
      if (sequence !== null && sequence !== seg.lastReplySequence)
        this.updateTurn(seg.key, (s) => ({
          ...s,
          lastReplySequence: sequence,
        }));
      return;
    }
    const drift = diffRows(seg.log.rows, persisted.rows).filter(
      ({ index, fields }) =>
        !(
          seg.log.rows[index]?.key === seg.recoveredError?.key &&
          index === seg.log.rows.length - 1 &&
          index >= persisted.rows.length &&
          fields.length === 1 &&
          fields[0] === "missing"
        ),
    );
    if (drift.length > 0 && !seg.stopped && !seg.frozen) {
      this.deps.report("finish", {
        turnId: seg.log.turnId,
        cursor: seg.log.cursor,
        diffs: formatDiffs(drift),
      });
    }
    const reconciled = reconcileTurn(seg, persisted);
    // A slow Stop's end is said before the turn's last rows are saved; the
    // turn waits for them, so the rows after it have a known place.
    if (!this.holdsForStoppedRows(seg, reconciled))
      this.updateTurn(seg.key, () => reconciled);
    const index = this.segments.findIndex((s) => s.key === seg.key);
    const prompt = this.segments[index - 1];
    const row = rows.find((r) => r.sequence === persisted.start - 1);
    if (
      prompt?.kind === "user" &&
      prompt.sequence === null &&
      row?.role === "user" &&
      (!prompt.persistedId || row.id === prompt.persistedId)
    ) {
      this.segments[index - 1] = withPromptRow(prompt, row);
      this.placeGapBefore(index - 1, view, rows);
    }
  }

  // With nothing running, a prompt whose turn never reached this client (a
  // stop before its first entry, a lost send) takes its row, and rows after
  // the tail's end are shown as persisted, above any prompt still without one.
  private settleTail(view: SessionView, rows: readonly PersistedRow[]) {
    const unwritten = this.takeUnwrittenPrompts(view, rows);
    const last = this.segments[this.segments.length - 1];
    let placed = true;
    if (
      last?.kind === "user" &&
      last.origin === "sent" &&
      last.sequence === null
    ) {
      const floor = promptFloor(
        this.segments,
        this.segments.length - 1,
        this.ownedFrom,
      );
      const row = locatePrompt(last, rows, floor);
      if (row) {
        this.segments[this.segments.length - 1] = withPromptRow(last, row);
        this.placeGapBefore(this.segments.length - 1, view, rows);
      } else placed = false;
    }
    const gap =
      this.ownedFrom === null || !placed
        ? null
        : gapSegment(this.segments, Infinity, rows, windowStart(view, rows));
    if (gap) this.segments.push(gap);
    this.putBack(unwritten);
  }

  // A prompt sent from a tab that had not read another tab's or device's
  // turn takes its row after that turn's; once it has its row, that turn
  // shows above it.
  private placeGapBefore(
    index: number,
    view: SessionView,
    rows: readonly PersistedRow[],
  ) {
    const gap = gapBeforePrompt(
      this.segments,
      index,
      this.ownedFrom,
      rows,
      windowStart(view, rows),
    );
    if (gap) this.segments.splice(index, 0, gap);
  }

  /**
   * The prompts at the tail's end the session holds no row for: a send that
   * never arrived, or has not been written yet. They leave the tail while
   * the rows the session wrote meanwhile are placed, then go back after them.
   */
  private takeUnwrittenPrompts(
    view: SessionView,
    rows: readonly PersistedRow[],
  ) {
    // A window that starts past a prompt's place can't show it has no row.
    const start = windowStart(view, rows);
    const taken: UserSegment[] = [];
    for (;;) {
      const index = this.segments.length - 1;
      const last = this.segments[index];
      if (last?.kind !== "user" || !this.isUnwritten(last, index, rows, start))
        break;
      taken.unshift(last);
      this.segments.pop();
    }
    if (taken.length && this.segments.length === 0) this.ownedFrom = null;
    return taken;
  }

  // A send whose row the session lacks, in a window that reaches its place.
  private isUnwritten(
    prompt: UserSegment,
    index: number,
    rows: readonly PersistedRow[],
    windowStart: number,
  ) {
    return (
      prompt.origin === "sent" &&
      prompt.sequence === null &&
      !!prompt.persistedId &&
      !locatePrompt(prompt, rows, null) &&
      windowStart <= promptFloor(this.segments, index, this.ownedFrom)
    );
  }

  private putBack(prompts: readonly UserSegment[]) {
    if (prompts.length === 0) return;
    this.claimTail(this.nextSequence());
    this.segments.push(...prompts);
  }

  // The backend keys a send's row on its sender and the send's `message_id`; a
  // kickoff's row takes the expert's id instead.
  private rowIdOf(body: { message_id: string; expert_kickoff: boolean }) {
    if (!this.userId || body.expert_kickoff) return null;
    return persistedPromptId(this.userId, this.sessionId, body.message_id);
  }

  private claimTail(from: number) {
    if (this.ownedFrom === null || from < this.ownedFrom) this.ownedFrom = from;
  }

  /**
   * A turn attached from a view read before its prompt row was written (a
   * chat another chat opens gets its prompt as the turn starts) claims the
   * tail from the prompt's own sequence. A checkpoint names where the turn's
   * rows begin: the rows before it, the prompt among them, are history the
   * view draws, so the tail gives them back.
   */
  private fitTailToTurnStart(key: string, start: number | undefined) {
    if (!this.handlers.tasksOn) return;
    if (start === undefined || this.ownedFrom === null) return;
    if (this.segments[0]?.key !== key || start <= this.ownedFrom) return;
    this.ownedFrom = start;
  }

  private nextSequence() {
    return this.ownedFrom !== null && this.segments.length > 0
      ? (tailEndSequence(this.segments) ?? this.ownedFrom) + 1
      : (this.lastViewMaxSequence ?? -1) + 1;
  }

  private checkProtocol(key: string) {
    const seg = this.segmentByKey(key);
    if (seg?.kind !== "turn") return;
    const book = this.bookkeeping(key);
    const fresh = seg.log.protocolErrors.slice(book.reportedErrors);
    book.reportedErrors = seg.log.protocolErrors.length;
    for (const error of fresh) {
      this.deps.report("protocol_error", {
        turnId: seg.log.turnId,
        cursor: seg.log.cursor,
        ...error,
      });
    }
    if (fresh.some((e) => RESYNC_REASONS.has(e.reason))) {
      void this.resync(key, null);
    }
  }

  private async verifyCheckpoints(key: string) {
    const book = this.bookkeeping(key);
    let seg = this.segmentByKey(key);
    while (seg?.kind === "turn" && book.verified < seg.log.checkpoints.length) {
      const checkpoint = seg.log.checkpoints[book.verified++];
      const digest = await sha256Hex(checkpoint.canonical);
      seg = this.segmentByKey(key);
      if (digest === null || digest === checkpoint.digest) continue;
      if (seg?.kind !== "turn") return;
      this.deps.report("checkpoint", {
        turnId: seg.log.turnId,
        entryId: checkpoint.entryId,
        rows: checkpoint.rows,
        serverDigest: checkpoint.digest,
        clientDigest: digest,
      });
      void this.resync(key, {
        entry_id: checkpoint.entryId,
        rows: checkpoint.rows,
        sequence: checkpoint.sequence,
      });
      return;
    }
  }

  // ── Plumbing ───────────────────────────────────────────────────────────

  private onVisible = () => {
    if (document.visibilityState === "hidden") {
      this.hiddenAt ??= Date.now();
      return;
    }
    const away = this.hiddenAt === null ? 0 : Date.now() - this.hiddenAt;
    this.hiddenAt = null;
    this.wake(away);
  };

  private onOnline = () => {
    if (this.notice === "offline") this.notice = null;
    this.resetFailures();
    this.wake();
    this.emitNow();
  };

  private onOffline = () => {
    if (this.runningTurn() && !this.isLive()) {
      this.notice = "offline";
      this.emitNow();
    }
  };

  private wake(away = 0) {
    const unresolved = this.unresolvedPost;
    this.unresolvedPost = null;
    // A turn followed meanwhile, maybe another's, decides it once it ends.
    if (unresolved && this.runningTurn()) this.sendsBehindTurn.push(unresolved);
    if (unresolved && !this.runningTurn())
      void this.recoverUnknownTurn(unresolved.lost, unresolved.end);
    // A send still waiting for its turn is otherwise given up only at the next tick.
    else if (this.isPostPending()) this.dropIfSilent();
    else if (away > WAKE_REREAD_MS && this.isIdle() && !this.recovering)
      void this.reread();
    else this.ensureConnected();
  }

  // Another tab, device or the server may have moved an idle chat on meanwhile.
  private async reread(attempt = 0) {
    // One read at a time, whatever asks for it (a word, a wake, a retry):
    // a later ask is owed and read once this one lands.
    if (this.rereading) {
      this.rereadOwedAt = ++this.readClock;
      return;
    }
    if (this.rereadTimer) clearTimeout(this.rereadTimer);
    this.rereadTimer = null;
    // One read at a time, so an older answer can't land after a newer one.
    this.rereading = true;
    const asked = this.readClock;
    let view: SessionView | null;
    try {
      view = await this.fetchView();
    } finally {
      this.rereading = false;
    }
    if (this.disposed) return;
    if (view) {
      this.observe(view);
      this.settleOwedReread();
      // A stopped turn whose last rows are not saved yet is read again on a
      // failed read's schedule; an owed read that just started does it instead.
      if (this.rereading || !this.awaitsStoppedRows()) return;
    }
    const delay = REREAD_RETRY_MS[attempt];
    if (delay === undefined) {
      // The tries are spent; a word said during the last one, which failed,
      // had no read of its own, so it gets tries of its own.
      if (!view && this.rereadOwedAt > asked) this.settleOwedReread();
      return;
    }
    this.rereadTimer = setTimeout(() => {
      this.rereadTimer = null;
      if (this.isIdle() && !this.rereading) void this.reread(attempt + 1);
    }, delay);
  }

  // The latest turn was stopped, and a read found its last rows unsaved not
  // long ago.
  private awaitsStoppedRows() {
    const last = this.segments.findLast(
      (s): s is TurnSegment => s.kind === "turn",
    );
    if (!last?.stopped || last.reconciled) return false;
    const since = this.turns.get(last.key)?.awaitingRowsSince ?? null;
    return since !== null && Date.now() - since < STOPPED_ROWS_WAIT_MS;
  }

  // A stopped turn with a row on screen the session has not saved waits for
  // it, for a while: a stop that saves no marker never saves that row.
  private holdsForStoppedRows(seg: TurnSegment, reconciled: TurnSegment) {
    if (!seg.stopped || reconciled.log.rows.every((r) => r.sequence !== null))
      return false;
    const book = this.bookkeeping(seg.key);
    book.awaitingRowsSince ??= Date.now();
    return Date.now() - book.awaitingRowsSince < STOPPED_ROWS_WAIT_MS;
  }

  private ensureTicking() {
    if (this.tickTimer) return;
    this.tickTimer = setInterval(() => this.tick(), TICK_MS);
  }

  // Liveness and rotation; a hidden tab's timers are not to be trusted.
  private tick() {
    const slot = this.slot;
    if (!slot && !this.runningTurn()) {
      if (this.tickTimer) clearInterval(this.tickTimer);
      this.tickTimer = null;
      return;
    }
    if (!slot || this.dropIfSilent()) return;
    if (document.visibilityState === "hidden") return;
    if (!this.rotating && Date.now() - slot.openedAt >= ROTATE_AFTER_MS)
      this.rotate();
  }

  // The slot is cleared before the recovery starts, so the tick and a wake
  // never both recover one connection.
  private dropIfSilent() {
    const slot = this.slot;
    if (!slot || document.visibilityState === "hidden") return false;
    if (Date.now() - slot.lastFrameAt < LIVENESS_MS) return false;
    slot.closedByClient = true;
    slot.controller.abort();
    this.slot = null;
    // A send that went silent before naming its turn may never have arrived.
    if (slot.turnId === null)
      this.findLostTurn(slot, {
        kind: "failed",
        error: new UnconfirmedSendError(slot.prompt),
      });
    else this.retry(slot);
    return true;
  }

  // Rebuilding from the DB view: no other trigger reconnects meanwhile, and
  // a rebuild past 2 s shows an inline "catching up".
  private async recover<T>(work: () => Promise<T>) {
    this.recovering = true;
    const timer = setTimeout(() => {
      this.notice = "catching-up";
      this.emitNow();
    }, CATCHING_UP_AFTER_MS);
    try {
      return await work();
    } finally {
      this.recovering = false;
      clearTimeout(timer);
      if (this.notice === "catching-up") this.notice = null;
      this.emit();
      this.settleOwedReread();
    }
  }

  private async fetchView() {
    const started = ++this.readClock;
    try {
      const view = await (this.boundFetchSession ?? this.deps.fetchSession)();
      // Only a read that came back covers a word said before it started.
      if (view) this.readCoveredAt = Math.max(this.readCoveredAt, started);
      return view;
    } catch {
      return null;
    }
  }

  private runningTurn(): TurnSegment | null {
    for (let i = this.segments.length - 1; i >= 0; i--) {
      const seg = this.segments[i];
      if (seg.kind !== "turn") continue;
      return seg.ended || seg.stopped ? null : seg;
    }
    return null;
  }

  /** A send's request is open and has named no turn yet: a send now is
   *  refused with `SendInFlightError`. */
  isPostPending() {
    return this.slot?.kind === "post" && this.slot.turnId === null;
  }

  private isLive() {
    return (
      !!this.slot &&
      this.slot.frames > 0 &&
      Date.now() - this.slot.lastFrameAt < LIVENESS_MS
    );
  }

  private turnFor(turnId: string): TurnSegment | null {
    const seg = this.segments.find(
      (s): s is TurnSegment => s.kind === "turn" && s.log.turnId === turnId,
    );
    return seg ?? null;
  }

  private segmentByKey(key: string) {
    return this.segments.find((s) => s.key === key) ?? null;
  }

  private updateTurn(key: string, patch: (seg: TurnSegment) => TurnSegment) {
    const index = this.segments.findIndex((s) => s.key === key);
    const seg = this.segments[index];
    if (seg?.kind === "turn") this.segments[index] = patch(seg);
  }

  private bookkeeping(key: string) {
    let book = this.turns.get(key);
    if (!book) {
      book = {
        verified: 0,
        reportedErrors: 0,
        resyncs: 0,
        sawModeChange: false,
        awaitingRowsSince: null,
      };
      this.turns.set(key, book);
    }
    return book;
  }

  private resetFailures() {
    this.failures = 0;
    this.denials = 0;
    this.anomalyShown = false;
    if (this.notice === "reconnecting" || this.notice === "offline") {
      this.notice = null;
    }
  }

  private abortSlot() {
    const slot = this.slot;
    this.slot = null;
    if (!slot) return;
    slot.closedByClient = true;
    slot.controller.abort();
  }

  private abortConnections() {
    this.abortSlot();
    const rotating = this.rotating;
    this.rotating = null;
    if (rotating) {
      rotating.closedByClient = true;
      rotating.controller.abort();
    }
  }

  // Stops the retry timer. With `keepCheck` the check it carried still decides
  // its send, from the list; without it, that send's recovery is over.
  private clearRetry({ keepCheck }: { keepCheck: boolean }) {
    if (this.retryTimer) clearTimeout(this.retryTimer);
    this.retryTimer = null;
    if (keepCheck && this.retryingSend)
      this.sendsBehindTurn.push(this.retryingSend);
    this.retryingSend = null;
  }

  private streamUrl() {
    return `${this.deps.baseUrl()}/api/chat/sessions/${this.sessionId}/stream`;
  }

  private resumeUrl(turnId: string, cursor: string | null) {
    const params = new URLSearchParams({
      turn: turnId,
      after: cursor ?? "0-0",
    });
    return `${this.streamUrl()}?${params}`;
  }

  private emit() {
    if (this.emitTimer) return;
    this.emitTimer = setTimeout(() => {
      this.emitTimer = null;
      this.emitNow();
    }, EMIT_THROTTLE_MS);
  }

  private emitNow() {
    if (this.emitTimer) clearTimeout(this.emitTimer);
    this.emitTimer = null;
    this.snapshot = this.buildSnapshot();
    for (const listener of this.listeners) listener();
  }

  private buildSnapshot(): RuntimeSnapshot {
    return {
      segments: this.segments.map((seg) => this.reveal.display(seg)),
      ownedFrom: this.ownedFrom,
      phase: this.phase(),
      notice: this.notice,
      error: this.error,
      stopped: this.stopped,
      probing: this.probes > 0,
    };
  }

  private phase(): RuntimePhase {
    if (this.isPostPending()) return "connecting";
    const running = this.runningTurn();
    if (running) return this.isLive() ? "live" : "resuming";
    if (this.error) return "failed";
    const last = this.segments.findLast(
      (s): s is TurnSegment => s.kind === "turn",
    );
    if (!last || last.stopped) return "idle";
    return last.log.status === "failed" ? "failed" : "finished";
  }
}

const runtimes = new Map<string, TurnRuntime>();
// A runtime holds its turns' rows; idle ones beyond this are dropped.
const MAX_RUNTIMES = 5;

export function getTurnRuntime(
  sessionId: string,
  deps: Partial<RuntimeDeps> = {},
) {
  const existing = runtimes.get(sessionId);
  if (existing) {
    runtimes.delete(sessionId);
    runtimes.set(sessionId, existing);
    return existing;
  }
  const runtime = new TurnRuntime(sessionId, {
    ...defaultDeps(sessionId),
    ...deps,
  });
  runtimes.set(sessionId, runtime);
  for (const [id, other] of runtimes) {
    if (runtimes.size <= MAX_RUNTIMES) break;
    if (id !== sessionId && other.isIdle()) {
      other.dispose();
      runtimes.delete(id);
    }
  }
  return runtime;
}

export function resetTurnRuntimes() {
  for (const runtime of runtimes.values()) runtime.dispose();
  runtimes.clear();
}

function defaultDeps(sessionId: string): RuntimeDeps {
  return {
    baseUrl: () => environment.getAGPTServerBaseUrl(),
    headers: getCopilotAuthHeaders,
    // The token devtool reads the `: usage` comments off the same response.
    fetch: holdBehindStops(
      sessionId,
      withRefusedScopeHandling(
        isTokenDevtoolEnabled()
          ? createUsageCapturingFetch(sessionId)
          : (input, init) => fetch(input, init),
      ),
    ),
    fetchSession: async () => {
      const response = await getV2GetSession(sessionId);
      return response.status === 200 ? (response.data as SessionView) : null;
    },
    viewerId: () =>
      ImpersonationState.get() ?? useAuthStore.getState().user?.id ?? null,
    toast: (options) => toast(options),
    report: (kind, extra) =>
      Sentry.captureMessage(`copilot stream drift: ${kind}`, {
        level: "warning",
        tags: { stream_drift: kind },
        extra: { sessionId, ...extra },
      }),
  };
}

function userMessage(id: string, input: SendInput): UIMessage {
  const parts =
    "parts" in input
      ? input.parts
      : [
          ...(input.files ?? []),
          ...(input.text
            ? [
                {
                  type: "text" as const,
                  text: input.text,
                  state: "done" as const,
                },
              ]
            : []),
        ];
  return {
    id,
    role: "user",
    parts,
    ...(input.metadata ? { metadata: input.metadata } : {}),
  };
}

function str(value: unknown): string {
  return typeof value === "string" ? value : "";
}

// The first sequence a view can show anything about: its rows are a window
// onto the session unless it says there are no more.
function windowStart(view: SessionView, rows: readonly PersistedRow[]) {
  return view.has_more_messages === false
    ? -Infinity
    : (rows[0]?.sequence ?? Infinity);
}

// JSON stays as sent, since the error handler reads its detail; a proxy's
// HTML page or an empty body is replaced by words.
function refusalText({ status, body }: { status: number; body: unknown }) {
  if (body !== null && typeof body !== "string") return JSON.stringify(body);
  if (body && !body.trimStart().startsWith("<")) return body;
  return `Couldn't reach the server (HTTP ${status}).`;
}

/**
 * A 4xx the app never provokes on purpose: not a sign-in (401), a gone chat
 * (404), a usage limit (429), or a timeout or busy session a resend can pass.
 */
export function isUnexpectedRefusal(status: number) {
  return status >= 400 && status < 500 && !EXPECTED_4XX.has(status);
}

// 402: the account has no plan, a state the app expects and offers plans for.
const EXPECTED_4XX = new Set([401, 402, 404, 408, 409, 425, 429]);

/** A send the server refused; its status says whether a resend can help. */
export class SendRefusedError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "SendRefusedError";
  }
}

// Sentry flattens a 422's error objects to "[Object]"; keep each one's place and
// reason as a line, and leave out its `input`, which can hold the user's message.
function reportableBody(body: unknown) {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (!Array.isArray(detail)) return body;
  return {
    ...(body as object),
    detail: detail.map(
      (item: { loc?: unknown; msg?: unknown } | null) =>
        `${Array.isArray(item?.loc) ? item.loc.join(".") : ""}: ${String(item?.msg)}`,
    ),
  };
}

// FastAPI's 422 for a message over the request model's max_length; the composer has no cap.
function isMessageTooLong(body: unknown) {
  const detail = (body as { detail?: unknown } | null)?.detail;
  return (
    Array.isArray(detail) &&
    detail.some(
      (item: { type?: unknown; loc?: unknown }) =>
        item?.type === "string_too_long" &&
        Array.isArray(item.loc) &&
        item.loc.at(-1) === "message",
    )
  );
}

/** A send refused because the message is longer than the server takes. */
export class MessageTooLongError extends SendRefusedError {
  constructor(message: string, status: number) {
    super(message, status);
    this.name = "MessageTooLongError";
  }
}

// The error for a send no check found a row for. A network error offers Send
// again, as a silent request does, while its prompt can still be sent again
// (`resendable`); the resend reuses the first `message_id`.
function lostSendError(
  lost: Lost,
  end: ConnectionEnd,
  resendable: UserSegment | null,
): Error {
  if (end.kind !== "failed" || !(end.error instanceof Error))
    return new Error(lost.syntheticError ?? "The connection closed early.");
  if (end.error.name === "TypeError" && resendable)
    return new DroppedSendError(resendable.key, end.error);
  return end.error;
}

/**
 * A send whose connection went silent, and that the session has no row for;
 * Send again posts it under its first id.
 */
export class UnconfirmedSendError extends Error {
  /** `prompt`: the key of the message whose request was lost. */
  constructor(
    readonly prompt: string | null = null,
    message = "The connection stalled before the server confirmed your message.",
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = "UnconfirmedSendError";
  }
}

/** The same, for a send whose request failed on the network, as when offline. */
export class DroppedSendError extends UnconfirmedSendError {
  constructor(prompt: string | null, cause: Error) {
    super(prompt, cause.message, { cause });
    this.name = "DroppedSendError";
  }
}

/** A send while another still waits on its answer, refused rather than lost. */
export class SendInFlightError extends Error {
  constructor() {
    super(
      "Another message is still being sent. Send this one again in a moment.",
    );
    this.name = "SendInFlightError";
  }
}

/** The session the chat follows is gone. */
export class ChatUnavailableError extends Error {
  constructor() {
    super("This chat is no longer available.");
    this.name = "ChatUnavailableError";
  }
}

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
