// Background upload queue for recording parts.
//
// The queue exists so the network is never on the critical path of the
// recording. Parts are already durable in IndexedDB by the time they get
// here, so a failure is a retry, not an error: nothing is surfaced to the
// user while they are still talking, and a dropped connection just parks
// the queue until the browser says it is back.

import {
  discardBrainDump,
  uploadBrainDumpPart,
} from "@/app/api/__generated__/endpoints/brain-dump/brain-dump";
import { DISCARDED_RECORDING_DETAIL } from "@/app/api/mutators/request-failure-log";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import * as Sentry from "@sentry/nextjs";
import { useEffect, useRef, useState } from "react";
import {
  getAbandonedRecordings,
  markPartUploaded,
  partId,
  RecordingPart,
} from "./recordingStore";

const RETRY_DELAYS_MS = [1000, 3000, 8000];
const FLUSH_PASSES = 3;

// 408 and 429 are the server asking us to come back. Every other 4xx is a
// verdict on the request itself — a part over the size cap, a body the
// server will not accept, an expired session — and retrying it produces
// the identical rejection three more times.
const RETRYABLE_CLIENT_STATUSES = [408, 429];

// `resent` marks a take sent again from the browser's copy, which the server
// accepts even after the take was discarded (Back after a skip).
type QueuedPart = RecordingPart & { resent?: boolean };

// `refusedWith` is the status the server last refused the head part with,
// null when no answer came back.
export type UploadResult =
  | { uploaded: true }
  | { uploaded: false; refusedWith: number | null };

const UPLOADED: UploadResult = { uploaded: true };
const NOT_UPLOADED: UploadResult = { uploaded: false, refusedWith: null };

export function useUploadQueue(userID?: string) {
  const queueRef = useRef<QueuedPart[]>([]);
  const drainRef = useRef<Promise<void> | null>(null);
  // Bumped by `reset()`. A drain sitting on an upload holds a reference to a
  // queue that a restart has since replaced, and everything it does when the
  // upload lands — dropping the head, updating the count, marking the part
  // uploaded, resolving `flush()` — would land on the new take instead.
  const takeRef = useRef(0);
  // The take whose refusal was last reported: once a take is discarded every
  // later part of it is refused too, and one report says it all.
  const reportedTakeRef = useRef<number | null>(null);
  const freedTakeRef = useRef<number | null>(null);
  const refusedWithRef = useRef<number | null>(null);
  // Uploads go on after the step unmounts (Back), and the take is then no
  // longer being recorded: the recovery prompt may have thrown it away.
  const isMountedRef = useRef(false);
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);
  const [pendingCount, setPendingCount] = useState(0);

  const [isOffline, setIsOffline] = useState(false);
  useEffect(() => {
    function handleOnline() {
      setIsOffline(false);
      void drain();
    }
    function handleOffline() {
      setIsOffline(true);
    }
    setIsOffline(typeof navigator !== "undefined" && !navigator.onLine);
    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);
    return () => {
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
    };
  }, []);

  // Returns the IN-FLIGHT drain rather than a no-op when one is already
  // running. A bare `return` here resolves instantly, which made `flush()`
  // await nothing, observe the not-yet-uploaded tail and report failure —
  // on every single dump, since the final chunk is enqueued microseconds
  // before "I'm done" runs.
  function drain(): Promise<void> {
    if (drainRef.current) return drainRef.current;
    const take = takeRef.current;
    const running = drainQueue(take).finally(() => {
      // A drain from a discarded take must not clear the handle of the one
      // now running for the new take.
      if (takeRef.current === take) drainRef.current = null;
    });
    drainRef.current = running;
    return running;
  }

  async function drainQueue(take: number) {
    while (takeRef.current === take && queueRef.current.length > 0) {
      const part = queueRef.current[0];
      const result = await uploadWithRetries(
        part,
        () => takeRef.current === take,
        () => reportDiscardedWhileRecording(take, part),
        () => freeAbandonedTakes(take, part),
      );
      if (takeRef.current !== take) return;
      if (!result.uploaded) {
        refusedWithRef.current = result.refusedWith;
        // Leave it at the head — reconnecting replays from here so
        // parts still reach the server in order.
        return;
      }
      queueRef.current = queueRef.current.slice(1);
      setPendingCount(queueRef.current.length);
      // Bookkeeping only, and the part is already on the server. Where
      // IndexedDB is unavailable this rejects — and an unhandled
      // rejection here would take out `flush()` (reporting failure for a
      // dump that fully uploaded) and leave `enqueue()`'s `void drain()`
      // dangling.
      await markPartUploaded(part.id).catch(() => undefined);
    }
  }

  function enqueue(part: QueuedPart) {
    queueRef.current = [...queueRef.current, part];
    setPendingCount(queueRef.current.length);
    void drain();
  }

  // Called on "I'm done": every part must be at the server before
  // finalize runs, otherwise the assembled audio would have holes.
  //
  // Loops because a part can be enqueued in the gap between the running
  // drain emptying the queue and this check — one extra pass catches the
  // straggler, and the bound stops a pathological ping-pong.
  async function flush(): Promise<UploadResult> {
    const take = takeRef.current;
    for (let attempt = 0; attempt < FLUSH_PASSES; attempt++) {
      await drain();
      // The take this was flushing has been thrown away. An empty queue now
      // says nothing about it, and answering "all uploaded" would finalize a
      // recording the server has already been told to discard.
      if (takeRef.current !== take) return NOT_UPLOADED;
      if (queueRef.current.length === 0) return UPLOADED;
    }
    if (queueRef.current.length === 0) return UPLOADED;
    return { uploaded: false, refusedWith: refusedWithRef.current };
  }

  function reset() {
    takeRef.current += 1;
    queueRef.current = [];
    // A drain mid-upload belongs to the take just discarded and will stop on
    // the bumped counter. Dropping the handle lets the next enqueue start a
    // drain for the new take instead of waiting behind that one.
    drainRef.current = null;
    setPendingCount(0);
  }

  // This tab never threw the take away, yet the server has (a second tab's
  // recovery prompt can), and the person is still talking into a take it
  // will not keep. The request log leaves the refusal as a breadcrumb, since
  // nearly all of them are parts of a take this tab threw away, so the
  // report comes from here.
  function reportDiscardedWhileRecording(take: number, part: QueuedPart) {
    if (!isMountedRef.current || reportedTakeRef.current === take) return;
    reportedTakeRef.current = take;
    Sentry.captureMessage(
      "Brain dump part refused: its take was discarded while being recorded",
      {
        level: "error",
        fingerprint: ["brain-dump-take-discarded-while-recording"],
        tags: { component: "useUploadQueue" },
        extra: { partIndex: part.partIndex },
      },
    );
  }

  // Once per take: a slot still held after this belongs to a take this
  // browser has no record of, and only the server's expiry frees it.
  async function freeAbandonedTakes(take: number, part: QueuedPart) {
    if (freedTakeRef.current === take) return;
    freedTakeRef.current = take;
    await discardAbandonedTakes(userID, part.recordingId);
  }

  return { enqueue, flush, reset, pendingCount, isOffline };
}

// The server holds only a few unfinished takes per account, and a take left
// by a tab closed mid-recording keeps its place for hours.
async function discardAbandonedTakes(
  userID: string | undefined,
  refusedRecordingId: string,
) {
  const abandoned = await getAbandonedRecordings(userID, Date.now()).catch(
    () => [],
  );
  await Promise.all(
    abandoned
      .filter((meta) => meta.recordingId !== refusedRecordingId)
      .map((meta) =>
        discardBrainDump({ recording_id: meta.recordingId }).catch(
          () => undefined,
        ),
      ),
  );
}

// Stops retrying once the take is discarded: a part 0 landing after that
// would claim the server row for a take nobody will finalize.
async function uploadWithRetries(
  part: QueuedPart,
  isCurrentTake: () => boolean,
  onDiscardedWhileRecording: () => void,
  onTooManyOpen: () => Promise<void>,
): Promise<UploadResult> {
  let refusedWith: number | null = null;
  for (let attempt = 0; attempt <= RETRY_DELAYS_MS.length; attempt++) {
    if (!isCurrentTake()) return NOT_UPLOADED;
    try {
      await uploadBrainDumpPart({
        file: part.blob,
        recording_id: part.recordingId,
        part_index: part.partIndex,
        resent: part.resent,
      });
      return UPLOADED;
    } catch (error) {
      refusedWith = error instanceof ApiError ? error.status : null;
      // A part the server will never accept would otherwise be retried
      // for 12s here and then again on every 3-second chunk that follows,
      // holding the whole queue — and its blobs — at the head for the
      // rest of the take.
      if (isPermanentFailure(error)) {
        // A take this tab threw away while the part was on its way is no
        // longer the current one, and its refusal is expected.
        if (isDiscardedRefusal(error) && isCurrentTake()) {
          onDiscardedWhileRecording();
        }
        return { uploaded: false, refusedWith };
      }
      // The parts route answers 429 when the account has too many takes open.
      if (refusedWith === 429) await onTooManyOpen();
      const delay = RETRY_DELAYS_MS[attempt];
      if (delay === undefined) return { uploaded: false, refusedWith };
      await new Promise((resolve) => setTimeout(resolve, delay));
    }
  }
  return { uploaded: false, refusedWith };
}

// The parts route answers 409 only for a part of a discarded take.
function isDiscardedRefusal(error: unknown) {
  return (
    error instanceof ApiError &&
    error.status === 409 &&
    error.message === DISCARDED_RECORDING_DETAIL
  );
}

function isPermanentFailure(error: unknown) {
  if (!(error instanceof ApiError)) return false;
  return (
    error.status >= 400 &&
    error.status < 500 &&
    !RETRYABLE_CLIENT_STATUSES.includes(error.status)
  );
}

export function buildPart(
  recordingId: string,
  partIndex: number,
  blob: Blob,
): RecordingPart {
  return {
    id: partId(recordingId, partIndex),
    recordingId,
    partIndex,
    blob,
    savedAt: Date.now(),
    uploaded: false,
  };
}
