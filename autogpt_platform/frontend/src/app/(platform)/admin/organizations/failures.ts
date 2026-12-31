import { ApiError } from "@/lib/api-error";

// Given by a server or a gateway that stopped waiting, not as a no.
const GAVE_UP = new Set([408, 499]);

// The server says no with a 4xx. Anything else, a dropped connection or a
// gateway that gave up, leaves open whether it did what was asked.
export function isRefusal(error: unknown): error is ApiError {
  return (
    error instanceof ApiError &&
    error.status >= 400 &&
    error.status < 500 &&
    !GAVE_UP.has(error.status)
  );
}

/** The server's own sentence for a no, and *unknown* when no answer came. */
export function describeFailure(error: unknown, unknown: string) {
  return isRefusal(error) ? toSentence(error.message) : unknown;
}

// A field's own check answers "Value error, email has a character that…".
function toSentence(message: string) {
  const plain = message
    .replace(/^Value error, /, "")
    // As its field is called here.
    .replace(/^This payment reference /, "This invoice ");
  return plain === message
    ? message
    : plain.charAt(0).toUpperCase() + plain.slice(1);
}
