// A message sent right after a Stop leaves the page once the Stop is answered.
// The Stop goes through the app's proxy and the message straight to the
// backend: one that arrived first would queue on the reply being stopped, and
// the Stop would discard it. A Stop itself never waits, and the composer
// offers none while a message is held (it shows "Sending").

/** The server answers a Stop within its 5 s wait for the executor, plus a
 *  round trip. */
const STOP_ANSWERED_WITHIN_MS = 8_000;

// By session id: the Stops still waited for, and whether the server took the
// message held for them.
const stops = new Map<string, Set<Promise<unknown>>>();
const held = new Map<string, Promise<boolean>>();

/** Sends a Stop at once and holds the next message until its answer. */
export function sendStop<T>(sessionId: string, request: () => Promise<T>) {
  const answer = request();
  const pending = stops.get(sessionId) ?? new Set();
  stops.set(sessionId, pending.add(answer));
  function settle() {
    pending.delete(answer);
  }
  answer.then(settle, settle);
  return answer;
}

/** `inner`, holding a message (a POST) sent while a Stop is unanswered. The
 *  caller sees a request in progress. */
export function holdBehindStops(
  sessionId: string,
  inner: typeof fetch,
): typeof fetch {
  return (input, init) => {
    const unanswered = stops.get(sessionId);
    if (init?.method !== "POST" || !unanswered?.size) return inner(input, init);
    const response = answeredOrGivenUp(unanswered).then(() =>
      inner(input, init),
    );
    const isTaken = response.then(
      (answer) => answer.ok,
      () => false,
    );
    held.set(sessionId, isTaken);
    void isTaken.then(() => {
      if (held.get(sessionId) === isTaken) held.delete(sessionId);
    });
    return response;
  };
}

/** For a follow-up typed behind a held message: whether that message has a
 *  turn to join, once the server has answered it. */
export async function heldMessageIsTaken(sessionId: string) {
  // The message gets its token before it reaches `holdBehindStops`, so while a
  // Stop is unanswered it may not be known here yet.
  const unanswered = stops.get(sessionId);
  if (unanswered?.size && !held.has(sessionId))
    await answeredOrGivenUp(unanswered);
  return (await held.get(sessionId)) ?? true;
}

/** Each Stop given up on is forgotten: it held one message, not every later
 *  one. A hidden page may never run again, so it holds nothing back. */
function answeredOrGivenUp(unanswered: Set<Promise<unknown>>) {
  const waitedFor = [...unanswered];
  return new Promise<void>((resolve) => {
    const timer = setTimeout(giveUp, STOP_ANSWERED_WITHIN_MS);
    document.addEventListener("visibilitychange", releaseIfHidden);
    void Promise.allSettled(waitedFor).then(release);
    releaseIfHidden();

    function giveUp() {
      waitedFor.forEach((stop) => unanswered.delete(stop));
      release();
    }

    function releaseIfHidden() {
      if (document.visibilityState === "hidden") release();
    }

    function release() {
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", releaseIfHidden);
      resolve();
    }
  });
}
