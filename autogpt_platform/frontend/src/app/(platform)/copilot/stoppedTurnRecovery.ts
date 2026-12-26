import type { WebSocketNotification } from "@/lib/autogpt-server-api/types";

/** How long an idle tab waits between reads while a stopped turn's last save
 *  may still land. About 8.5 minutes in all. */
export const STOPPED_TURN_RETRY_MS = [10_000, 30_000, 60_000, 120_000, 300_000];
/** Focus reads left once the timed reads run out, so a tab still recovers
 *  after an outage that outlasts them, without reading on every focus. */
export const STOPPED_TURN_FOCUS_READS = 3;
const TRACKED_TURNS = 32;

/** The part of `TurnRuntime` that stopped-turn recovery uses. */
export interface RereadableChat {
  readonly sessionId: string;
  rereadIfIdle(): void;
  trackSessionRead(): () => boolean;
}

/**
 * Keeps an idle tab reading the chat after a Stop until a read covers the
 * stopped turn's saved rows. Stop can end the stream before the engine saves
 * the partial answer, so the server sends `copilot_refresh` once the save
 * commits. That notice can be lost, so timed reads back off, then focus
 * reads a few times more. Completions and save notices can arrive in any
 * order: one session read covers every confirmed save, but a save for one
 * turn never acknowledges another still pending.
 */
export class StoppedTurnRecovery {
  // `undefined` stands for a turn this tab can't name: only the timed and
  // focus reads end its recovery.
  private readonly pending = new Set<string | undefined>();
  // A save notice can reach the socket before its own completion.
  private readonly confirmed: string[] = [];
  private savedRead: (() => boolean) | undefined;
  private timer: ReturnType<typeof setTimeout> | undefined;
  // Null while the timed reads run.
  private focusReadsLeft: number | null = null;
  private listening = false;

  constructor(private readonly chat: RereadableChat) {}

  /** True while timed or focus reads are still scheduled. */
  get active() {
    return this.listening;
  }

  onNotification(notification: WebSocketNotification) {
    if (!needsReread(notification, this.chat.sessionId)) return;
    if (
      notification.type === "copilot_completion" &&
      notification.cancelled === true
    ) {
      this.onStopped(notification.turn_id, notification.turn_saved === true);
    } else if (
      notification.type === "copilot_refresh" &&
      typeof notification.turn_id === "string"
    ) {
      this.onSaved(notification.turn_id);
    }
    this.chat.rereadIfIdle();
  }

  dispose() {
    this.clear();
  }

  private onStopped(id: unknown, turnSaved: boolean) {
    const saved =
      turnSaved || (typeof id === "string" && this.confirmed.includes(id));
    if (saved) {
      if (typeof id === "string") this.pending.delete(id);
    } else if (this.pending.size >= TRACKED_TURNS || typeof id !== "string") {
      this.pending.clear();
      this.pending.add(undefined);
    } else if (!this.pending.has(undefined)) {
      // Added beside any newer turn, never in its place: a late completion
      // for an older turn can't retire recovery for the newer one.
      this.pending.add(id);
    }
    // Even a save confirmed before its completion still needs a read.
    this.savedRead =
      this.pending.size === 0 ? this.chat.trackSessionRead() : undefined;
    this.restart();
  }

  private onSaved(id: string) {
    if (!this.confirmed.includes(id)) {
      this.confirmed.push(id);
      if (this.confirmed.length > TRACKED_TURNS) this.confirmed.shift();
    }
    // The notice confirms the write, not a read of it.
    this.pending.delete(id);
    if (this.pending.size === 0) this.savedRead = this.chat.trackSessionRead();
    // A fresh window, in case the first read of this save fails.
    this.restart();
  }

  private restart() {
    clearTimeout(this.timer);
    this.focusReadsLeft = null;
    this.schedule(0);
    if (!this.listening) {
      this.listening = true;
      window.addEventListener("focus", this.onFocus);
    }
  }

  private schedule(index: number) {
    const delay = STOPPED_TURN_RETRY_MS[index];
    if (delay === undefined) {
      this.focusReadsLeft = STOPPED_TURN_FOCUS_READS;
      return;
    }
    this.timer = setTimeout(() => {
      this.schedule(index + 1);
      this.check();
    }, delay);
  }

  private readonly onFocus = () => {
    if (this.focusReadsLeft !== null) this.focusReadsLeft -= 1;
    this.check();
    if (this.focusReadsLeft !== null && this.focusReadsLeft <= 0) this.clear();
  };

  private check() {
    if (this.savedRead?.()) {
      this.clear();
      return;
    }
    this.chat.rereadIfIdle();
  }

  private clear() {
    this.pending.clear();
    this.savedRead = undefined;
    this.focusReadsLeft = null;
    clearTimeout(this.timer);
    this.timer = undefined;
    if (this.listening) {
      this.listening = false;
      window.removeEventListener("focus", this.onFocus);
    }
  }
}

function needsReread(notification: WebSocketNotification, sessionId: string) {
  if (
    !("session_id" in notification) ||
    notification.session_id !== sessionId
  ) {
    return false;
  }
  // A slow Stop can finish the stream before the partial answer is saved.
  return (
    (notification.type === "copilot_completion" &&
      notification.event === "session_completed") ||
    (notification.type === "copilot_refresh" &&
      notification.event === "stopped_turn_saved")
  );
}
