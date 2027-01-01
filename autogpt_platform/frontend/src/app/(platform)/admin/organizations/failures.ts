import { SetupRefusalCode } from "@/app/api/__generated__/models/setupRefusalCode";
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

// A field's own check names itself in its answer's type (setup_refusals.py).
const CHARACTER_IN_ADDRESS = "character_in_address";
const CODES: string[] = [
  ...Object.values(SetupRefusalCode),
  CHARACTER_IN_ADDRESS,
];

export type RefusalCode =
  | NonNullable<SetupRefusalCode>
  | typeof CHARACTER_IN_ADDRESS;

/** Why the server says no, or null for a no without a code, or with one that
 * this page doesn't know. */
export function getRefusalCode(error: unknown): RefusalCode | null {
  if (!isRefusal(error)) return null;
  const { code, detail } = (error.response ?? {}) as Answer;
  const given = code ?? (Array.isArray(detail) ? detail[0]?.type : undefined);
  return isRefusalCode(given) ? given : null;
}

interface Answer {
  code?: unknown;
  detail?: unknown;
}

function isRefusalCode(value: unknown): value is RefusalCode {
  return typeof value === "string" && CODES.includes(value);
}

/** The server's own sentence for a no that it gave a code: asking the same
 * again gets the same answer. Null for anything else. */
export function describeRefusal(error: unknown) {
  return getRefusalCode(error) ? describeFailure(error, "") : null;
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
