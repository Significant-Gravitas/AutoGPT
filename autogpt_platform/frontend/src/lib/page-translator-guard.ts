import { capturePostHogEvent } from "@/services/analytics/posthog-capture";
import { PageTranslatorEvent } from "@/services/analytics/posthog-events";

type SkippedCall = "removeChild" | "insertBefore";

let skipReported = false;

/**
 * A page translator swaps React's text nodes for its own `<font>` elements, so
 * React's next `removeChild` or `insertBefore` there names a node that is no
 * longer a child, and the browser throws a NotFoundError
 * (facebook/react#11538). Every call still runs natively with the caller's own
 * arguments; only that NotFoundError is swallowed, and every other result,
 * errors included, is the browser's own.
 */
export function toleratePageTranslators() {
  const { removeChild, insertBefore } = Node.prototype;

  Node.prototype.removeChild = function <T extends Node>(
    this: Node,
    ...args: [child: T]
  ): T {
    try {
      return removeChild.apply(this, args) as T;
    } catch (error) {
      if (!isNotFoundError(error)) throw error;
      reportSkip("removeChild");
      return args[0];
    }
  };

  Node.prototype.insertBefore = function <T extends Node>(
    this: Node,
    ...args: [node: T, child: Node | null]
  ): T {
    try {
      return insertBefore.apply(this, args) as T;
    } catch (error) {
      if (!isNotFoundError(error)) throw error;
      reportSkip("insertBefore");
      return args[0];
    }
  };
}

function isNotFoundError(error: unknown) {
  return error instanceof DOMException && error.name === "NotFoundError";
}

// No console output: captureConsoleIntegration would send it to Sentry.
// Deferred so the commit React is in the middle of never runs analytics code.
function reportSkip(call: SkippedCall) {
  if (skipReported) return;
  skipReported = true;
  queueMicrotask(() =>
    capturePostHogEvent(PageTranslatorEvent.DOM_CALL_SKIPPED, {
      call,
      path: window.location.pathname,
    }),
  );
}
