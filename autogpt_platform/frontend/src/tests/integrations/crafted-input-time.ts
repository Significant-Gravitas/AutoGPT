// For a check that a crafted input can't hold the page's main thread: code
// that reads such an input in one pass takes milliseconds, the address check
// that once read it from every position took 4-9 s at posthog-js's longest
// property, and a second sits far from both.
export const CRAFTED_INPUT_LIMIT_MS = 1_000;
// Three tries of code that takes seconds fit, so it fails on the limit rather
// than on the test's own timeout.
export const CRAFTED_INPUT_TEST_TIMEOUT_MS = 60_000;

/**
 * How long `run` takes on its fastest try, out of up to three: one under the
 * limit ends it, so a runner that pauses gets two more tries.
 */
export function fastestTryMs(run: () => void) {
  let fastest = Infinity;
  for (
    let attempt = 0;
    attempt < 3 && fastest >= CRAFTED_INPUT_LIMIT_MS;
    attempt++
  ) {
    const started = performance.now();
    run();
    fastest = Math.min(fastest, performance.now() - started);
  }
  return fastest;
}
