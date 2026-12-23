// Stops still waiting for the server's answer, by session id. A Stop goes
// through the app's proxy and a message straight to the backend, so a message
// sent meanwhile can get there first; it says so (`after_stop`), or the server
// would queue it on the turn being stopped and the Stop would discard it.
const unanswered = new Map<string, number>();

export async function whileStopUnanswered<T>(
  sessionId: string,
  request: () => Promise<T>,
) {
  unanswered.set(sessionId, (unanswered.get(sessionId) ?? 0) + 1);
  try {
    return await request();
  } finally {
    const left = (unanswered.get(sessionId) ?? 1) - 1;
    if (left > 0) unanswered.set(sessionId, left);
    else unanswered.delete(sessionId);
  }
}

export function isStopUnanswered(sessionId: string) {
  return unanswered.has(sessionId);
}
