// The last organization switch anyone asked for, from whichever screen, until
// it is overtaken: page-wide, so it outlives the component that asked.
let latestOpen: symbol | null = null;
let stopWatching: (() => void) | null = null;

/**
 * Starts a switch, in place of any still under way. Answers whether it is
 * still the latest one.
 */
export function startPendingOpen() {
  dropPendingOpen();
  const open = Symbol();
  latestOpen = open;
  return () => latestOpen === open;
}

/** What the switch under way left running, stopped when it is dropped. */
export function stopWithPendingOpen(stop: () => void) {
  stopWatching?.();
  stopWatching = stop;
}

/**
 * Ends the switch under way, if any: one still waiting to start never does,
 * and nothing it left running goes on. The person went to another page, or a
 * test ended.
 */
export function dropPendingOpen() {
  latestOpen = null;
  stopWatching?.();
  stopWatching = null;
}
