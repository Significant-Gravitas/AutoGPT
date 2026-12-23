// The server holds a stopped turn's queue closed this long, so a Stop still
// unanswered after it hung or got lost, and is no reason to hold a message.
const COUNTS_FOR_MS = 10_000;

interface UnansweredStop {
  sentAt: number;
  /** A message already went out saying it came after this Stop. */
  announced: boolean;
}

// By session id. A Stop goes through the app's proxy and a message straight to
// the backend, so a message sent meanwhile can get there first; it says so
// (`after_stop`), or the server would queue it on the turn being stopped and
// the Stop would discard it.
const unanswered = new Map<string, Set<UnansweredStop>>();

export async function whileStopUnanswered<T>(
  sessionId: string,
  request: () => Promise<T>,
) {
  const stop: UnansweredStop = { sentAt: Date.now(), announced: false };
  const stops = unanswered.get(sessionId) ?? new Set();
  unanswered.set(sessionId, stops.add(stop));
  try {
    return await request();
  } finally {
    stops.delete(stop);
    if (stops.size === 0) unanswered.delete(sessionId);
  }
}

/**
 * Whether the message being sent now comes after a Stop the server has not
 * answered. Only the first message after a Stop does: a later one follows
 * that message's turn, which nobody stopped.
 */
export function takeUnansweredStop(sessionId: string) {
  let first = false;
  for (const stop of unanswered.get(sessionId) ?? []) {
    if (!stop.announced && Date.now() - stop.sentAt < COUNTS_FOR_MS)
      first = true;
    stop.announced = true;
  }
  return first;
}
