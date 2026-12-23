// A chat's Stops and messages reach the server in the order the person made
// them. A Stop goes through the app's proxy and a message straight to the
// backend, so a message sent right after a Stop could overtake it: the server
// queued it on the reply being stopped, and the Stop then discarded it.

/** The server answers a Stop within its 5 s wait for the executor, plus the
 *  round trip: 6.4 s was the slowest seen. A Stop past this is lost or hangs. */
const STOP_ANSWERED_WITHIN_MS = 8_000;

type Requests = Map<string, Set<Promise<unknown>>>;

// By session id, until each settles.
const stops: Requests = new Map();
const heldMessages: Requests = new Map();

/** Sends a Stop at once, or after a message still held behind an earlier one. */
export function sendStopInOrder<T>(
  sessionId: string,
  request: () => Promise<T>,
) {
  const answer = heldMessages.has(sessionId)
    ? afterHeldMessages(sessionId).then(request)
    : request();
  return track(stops, sessionId, answer);
}

/** Resolves once the server has taken, or refused, each message held here. */
export async function afterHeldMessages(sessionId: string) {
  await Promise.allSettled(heldMessages.get(sessionId) ?? []);
}

/**
 * `inner`, holding a message (a POST) sent while a Stop is unanswered until
 * the answer. The caller sees a request in progress, as it does while the
 * server waits for the stopped reply to end.
 */
export function sendMessagesInOrder(
  sessionId: string,
  inner: typeof fetch,
): typeof fetch {
  return (input, init) => {
    const earlierStops = [...(stops.get(sessionId) ?? [])];
    if (init?.method !== "POST" || earlierStops.length === 0)
      return inner(input, init);
    const { signal, ...unstoppable } = init;

    async function send() {
      await answeredOrGivenUp(earlierStops);
      if (!signal?.aborted) return inner(input, init);
      // Stopped again while it was held. It still goes out, ahead of that
      // Stop, so the chat keeps the message; its reply has no reader here.
      const response = await inner(input, unstoppable);
      await response.body?.cancel();
      return response;
    }

    const sent = track(heldMessages, sessionId, send());
    return new Promise((resolve, reject) => {
      signal?.addEventListener("abort", () => reject(signal.reason), {
        once: true,
      });
      sent.then(resolve, reject);
    });
  };
}

/** A hidden page may never run again, so it holds nothing back. */
function answeredOrGivenUp(earlierStops: Promise<unknown>[]) {
  return new Promise<void>((resolve) => {
    const timer = setTimeout(release, STOP_ANSWERED_WITHIN_MS);
    document.addEventListener("visibilitychange", releaseIfHidden);
    void Promise.allSettled(earlierStops).then(release);
    releaseIfHidden();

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

function track<T>(requests: Requests, sessionId: string, request: Promise<T>) {
  const pending = requests.get(sessionId) ?? new Set();
  requests.set(sessionId, pending.add(request));
  function settle() {
    pending.delete(request);
    if (pending.size === 0) requests.delete(sessionId);
  }
  request.then(settle, settle);
  return request;
}
